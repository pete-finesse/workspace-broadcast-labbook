"""Checks of the architecture adapter and the measures against the real modules.

GPT-2 always (needs the cached weights and lens); Qwen3.5-4B when WSB_QWEN=1.
  HF_HOME=... python -m pytest -q tests
"""
from __future__ import annotations

import os

import pytest
import torch

from wsb.hooks import capture_mlp_inputs, zeroed
from wsb.load import load
from wsb.measures import mlp_jacobian, mlp_jvp, random_unit

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = os.environ.get("WSB_MODELS", "gpt2" + (",qwen3.5-4b" if os.environ.get("WSB_QWEN") else "")).split(",")


@pytest.fixture(scope="module", params=MODELS)
def arch(request):
    return load(request.param, "float32", DEV)


def test_mlp_parts_match_module(arch):
    l = 2
    x = torch.randn(5, arch.d, device=DEV)
    b = arch.blocks[l]
    norm = b.ln_2 if arch.family == "gpt2" else b.post_attention_layernorm
    ref = b.mlp(norm(x))
    assert torch.allclose(arch.mlp(l)(x), ref, atol=1e-4, rtol=1e-4)


def test_mlp_jvp_matches_autograd(arch):
    l = 3
    mlp = arch.mlp(l)
    X = torch.randn(3, arch.d, device=DEV) * 5
    V = random_unit(4, arch.d, 0, DEV)
    got = mlp_jvp(mlp, X, V)
    for p in range(3):
        for k in range(4):
            _, ref = torch.func.jvp(lambda x: mlp(x[None])[0], (X[p],), (V[k],))
            assert torch.allclose(got[p, k], ref, atol=1e-3, rtol=1e-3)
    J = mlp_jacobian(mlp, X[:1])[0]
    assert torch.allclose(J @ V[0], got[0, 0], atol=1e-3, rtol=1e-3)


def test_head_output_factors(arch):
    """Wo per head reassembles the output projection; Wv per head matches the value projection."""
    for l in sorted({arch.n_layers // 2, *([3, 0] if arch.family != "gpt2" else [])}):
        hg = arch.heads(l)
        z = torch.randn(2, hg.n_heads * hg.head_dim, device=DEV)
        mod = hg.out_module
        bias = mod.bias if getattr(mod, "bias", None) is not None else 0
        ref = mod(z) - bias
        got = sum(hg.Wo[h] @ z[:, h * hg.head_dim:(h + 1) * hg.head_dim].T for h in range(hg.n_heads)).T
        assert torch.allclose(got, ref, atol=1e-3, rtol=1e-3), l
        x = torch.randn(2, arch.d, device=DEV)
        if arch.family == "gpt2":
            a = arch.blocks[l].attn
            raw = (x @ a.c_attn.weight)[:, 2 * arch.d:]
            ref_v = raw.reshape(2, hg.n_heads, hg.head_dim)
            # our Wv folds in ln_1's gain only, so compare on the gain-free part
            g = arch.blocks[l].ln_1.weight
            got_v = torch.einsum("hkn,mn->mhk", hg.Wv, x / g)
        elif hg.kind == "full":
            a = arch.blocks[l].self_attn
            ref_v = a.v_proj(x).reshape(2, -1, hg.head_dim).repeat_interleave(
                hg.n_heads // arch.cfg.num_key_value_heads, dim=1)
            from wsb.arch import norm_gain
            got_v = torch.einsum("hkn,mn->mhk", hg.Wv, x / norm_gain(arch.blocks[l].input_layernorm))
        else:
            a = arch.blocks[l].linear_attn
            ref_v = a.in_proj_qkv(x)[:, 2 * a.key_dim:].reshape(2, hg.n_heads, hg.head_dim)
            from wsb.arch import norm_gain
            got_v = torch.einsum("hkn,mn->mhk", hg.Wv, x / norm_gain(arch.blocks[l].input_layernorm))
        assert torch.allclose(got_v, ref_v, atol=1e-3, rtol=1e-3), l


def test_out_module_input_is_heads(arch):
    """The hooked output projection sees [B, T, n_heads * head_dim] in a real forward pass."""
    seen = {}
    ls = [0, 3] if arch.family != "gpt2" else [0]
    hs = [arch.head_layout(l)[0].register_forward_pre_hook(
        lambda m, a, l=l: seen.__setitem__(l, a[0].shape)) for l in ls]
    ids = arch.tok("The capital of France is", return_tensors="pt").input_ids.to(DEV)
    arch.model(ids)
    for h in hs:
        h.remove()
    for l in ls:
        _, H, hd = arch.head_layout(l)
        assert seen[l][-1] == H * hd


def test_zeroing(arch):
    ids = arch.tok("The capital of France is Paris, and the capital of Spain is", return_tensors="pt").input_ids.to(DEV)
    base = arch.model(ids).logits
    with zeroed(arch, []):
        same = arch.model(ids).logits
    assert torch.allclose(base, same)
    l = 1
    _, H, _ = arch.head_layout(l)
    st = {}
    with zeroed(arch, [("head", l, h) for h in range(H)] + [("neuron", l, i) for i in range(arch.n_neurons(l))]):
        out = arch.model(ids).logits
    assert not torch.allclose(base, out)
    with zeroed(arch, [("head", l, 0)], positions=[ids.shape[1] - 1]):
        o2 = arch.model(ids).logits
    assert torch.allclose(base[0, :-1], o2[0, :-1], atol=1e-4)      # earlier positions untouched (causal)
    with capture_mlp_inputs(arch, [2], st):
        arch.model(ids)
    assert st[2].shape[-1] == arch.d


def test_lens_readouts_consistent(arch):
    """direction_logits ranks tokens as the lens readout does, and lens vectors are its gradients."""
    l = arch.lens.source_layers[len(arch.lens.source_layers) // 2]
    ids = arch.tok("The Eiffel Tower is in the city of", return_tensors="pt").input_ids.to(DEV)
    st = {}
    from wsb.hooks import capture_residuals
    with capture_residuals(arch, [l], st):
        arch.model(ids)
    h = st[l][0, -3:].float()
    a, b = arch.lens_logits(h, l), arch.direction_logits(h, l)
    for r in range(3 if not isinstance(arch.final_norm, torch.nn.LayerNorm) else 0):   # LN bias shifts ranks
        assert torch.equal(a[r].topk(10).indices.sort().values, b[r].topk(10).indices.sort().values)
    toks = [int(t) for t in a[-1].topk(5).indices]
    u = arch.W_U[toks].float() * arch.g_final[None]
    if isinstance(arch.final_norm, torch.nn.LayerNorm):
        u = u - u.mean(-1, keepdim=True)
    raw = u @ arch.J(l)
    v = arch.lens_vectors(l, toks)
    assert torch.allclose(v, raw / raw.norm(dim=-1, keepdim=True), atol=1e-5)
    assert torch.allclose(raw @ h[-1], b[-1, toks], rtol=1e-3, atol=1e-2)


def test_jvp_norms_fast_path(arch):
    from wsb.measures import mlp_jvp_norms, mlp_jvp_norms_generic
    mlp = arch.mlp(5)
    X = torch.randn(7, arch.d, device=DEV) * 3
    V = random_unit(9, arch.d, 1, DEV)
    a, b = mlp_jvp_norms(mlp, X, V, budget=3e5), mlp_jvp_norms_generic(mlp, X, V)
    assert torch.allclose(a, b, rtol=1e-3, atol=1e-4)
