"""One interface over the two model families used here: GPT-2 (development) and Qwen3.5 (the hybrid
model of the experiments).

Everything the measures need is read from the loaded modules and the config, not assumed:
  - the residual blocks, the final norm and its gain, the unembedding
  - per layer: the MLP (its pre-norm and weights), the module whose input is the MLP's neuron
    activations, and the attention heads (their OV factors and the module whose input holds the
    per-head outputs)
  - the J-lens vector of a token at a layer:  v_t = J_l^T (g * W_U[t]), unit-normalised
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def norm_gain(norm: nn.Module) -> torch.Tensor:
    """Elementwise gain of a norm. RMS norms: read off as norm(ones), which covers both the w and the
    (1 + w) parameterisations. LayerNorm: its weight (norm(ones) would be 0 after centering)."""
    w = norm.weight
    if isinstance(norm, nn.LayerNorm):
        return w.detach().float()
    with torch.no_grad():
        return norm(torch.ones(1, w.shape[-1], dtype=w.dtype, device=w.device))[0].float()


@dataclass
class MLPParts:
    norm: nn.Module            # the block's pre-MLP norm
    kind: str                  # "swiglu" | "gelu"
    Wg: torch.Tensor           # [n, d] gate (swiglu) or fc (gelu) weight, float32
    bg: torch.Tensor | None
    Wu: torch.Tensor | None    # [n, d] up weight (swiglu only)
    Wd: torch.Tensor           # [d, n] down / output weight
    bd: torch.Tensor | None
    act: object                # elementwise activation

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """MLP block applied to a residual x (pre-norm included), in float32."""
        pre = self.norm(x.to(self.norm.weight.dtype)).float()
        g = pre @ self.Wg.T + (self.bg if self.bg is not None else 0)
        z = self.act(g) * (pre @ self.Wu.T) if self.kind == "swiglu" else self.act(g)
        return z @ self.Wd.T + (self.bd if self.bd is not None else 0)


@dataclass
class HeadGroup:
    """The attention heads of one layer."""
    layer: int
    kind: str                  # "full" (softmax attention) | "linear" (gated delta rule) | "gpt2"
    n_heads: int
    head_dim: int
    out_module: nn.Module      # its input is [.., n_heads * head_dim], head h in slice h*head_dim:(h+1)*head_dim
    Wv: torch.Tensor           # [n_heads, head_dim, d] value map per head (shared GQA block repeated), input-norm gain folded in
    Wo: torch.Tensor           # [n_heads, d, head_dim] output map per head
    approximate: bool          # True when the OV map ignores parts of the head (linear attention)


class Arch:
    def __init__(self, model: nn.Module, tok, lens):
        self.model, self.tok, self.lens = model, tok, lens
        self.cfg = model.config.get_text_config()
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            self.family = "gpt2"
            body = model.transformer
            self.blocks, self.final_norm, self.embed = body.h, body.ln_f, body.wte
        else:
            body = model.model
            if hasattr(body, "language_model"):
                body = body.language_model
            self.family = getattr(self.cfg, "model_type", "qwen")    # qwen3_5_text, qwen3, ...
            self.blocks, self.final_norm, self.embed = body.layers, body.norm, body.embed_tokens
        self.body = body
        self.n_layers = len(self.blocks)
        self.d = self.cfg.hidden_size
        self.W_U = model.get_output_embeddings().weight          # [V, d]
        self.g_final = norm_gain(self.final_norm)
        lt = getattr(self.cfg, "layer_types", None)
        self.layer_types = list(lt) if lt is not None else ["full_attention"] * self.n_layers
        if getattr(self.cfg, "num_experts", None) or getattr(self.cfg, "num_local_experts", None):
            raise RuntimeError("mixture-of-experts MLP: not supported by these measures")

    @property
    def device(self):
        return self.W_U.device

    # ---- facts ---------------------------------------------------------------------------------
    def facts(self) -> dict:
        c = self.cfg
        keys = ["num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
                "num_key_value_heads", "head_dim", "linear_num_value_heads", "linear_num_key_heads",
                "linear_key_head_dim", "linear_value_head_dim", "attn_output_gate", "num_experts",
                "tie_word_embeddings", "n_head", "n_inner", "activation_function", "hidden_act"]
        out = {k: getattr(c, k) for k in keys if hasattr(c, k)}
        out["family"] = self.family
        out["full_attention_layers"] = [i for i, t in enumerate(self.layer_types) if "full" in str(t)]
        out["linear_attention_layers"] = [i for i, t in enumerate(self.layer_types) if "linear" in str(t)]
        b = self.blocks[0]
        out["mlp_class"] = type(b.mlp).__name__
        out["mlp_dense"] = not any("expert" in n.lower() for n, _ in b.mlp.named_modules())
        out["block_children"] = {i: {n: type(m).__name__ for n, m in self.blocks[i].named_children()}
                                 for i in sorted({0, out["full_attention_layers"][0] if out["full_attention_layers"] else 0})}
        out["lens_layers"] = [self.lens.source_layers[0], self.lens.source_layers[-1]]
        return out

    # ---- MLP -----------------------------------------------------------------------------------
    def mlp(self, l: int) -> MLPParts:
        b = self.blocks[l]
        f = lambda t: None if t is None else t.detach().float()  # noqa: E731
        if self.family == "gpt2":
            m = b.mlp   # Conv1D: y = x @ W + b, W [in, out]
            return MLPParts(b.ln_2, "gelu", f(m.c_fc.weight).T.contiguous(), f(m.c_fc.bias), None,
                            f(m.c_proj.weight).T.contiguous(), f(m.c_proj.bias), m.act)
        m = b.mlp
        return MLPParts(b.post_attention_layernorm, "swiglu", f(m.gate_proj.weight), f(m.gate_proj.bias),
                        f(m.up_proj.weight), f(m.down_proj.weight), f(m.down_proj.bias), m.act_fn)

    def mlp_in_norm(self, l: int) -> nn.Module:
        """The norm whose INPUT is the residual the layer-l MLP reads (hook it to capture that residual)."""
        return self.blocks[l].ln_2 if self.family == "gpt2" else self.blocks[l].post_attention_layernorm

    def neuron_module(self, l: int) -> nn.Module:
        """Module whose input is the layer-l MLP neuron activations [.., n]."""
        return self.blocks[l].mlp.c_proj if self.family == "gpt2" else self.blocks[l].mlp.down_proj

    def n_neurons(self, l: int) -> int:
        return self.mlp(l).Wd.shape[1] if self.family == "gpt2" else self.blocks[l].mlp.down_proj.in_features

    def mlp_out_rows(self, l: int) -> torch.Tensor:
        """[n, d] output-weight direction of each layer-l MLP neuron."""
        return self.mlp(l).Wd.T.contiguous()

    # ---- attention heads -------------------------------------------------------------------------
    def heads(self, l: int) -> HeadGroup:
        b = self.blocks[l]
        f = lambda t: t.detach().float()  # noqa: E731
        if self.family == "gpt2":
            a = b.attn
            d, H = self.d, self.cfg.n_head
            hd = d // H
            Wv = f(a.c_attn.weight)[:, 2 * d: 3 * d].T                 # [d_out, d_in]
            Wv = Wv.reshape(H, hd, d) * norm_gain(b.ln_1)[None, None]
            Wo = f(a.c_proj.weight).T.reshape(d, H, hd).permute(1, 0, 2)   # [H, d, hd]
            return HeadGroup(l, "gpt2", H, hd, a.c_proj, Wv.contiguous(), Wo.contiguous(), False)
        g_in = norm_gain(b.input_layernorm)
        if "full" in str(self.layer_types[l]):
            a = b.self_attn
            H, KV, hd = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
            Wv = f(a.v_proj.weight).reshape(KV, hd, self.d)
            Wv = Wv.repeat_interleave(H // KV, dim=0) * g_in[None, None]   # q head h reads kv head h // (H/KV)
            Wo = f(a.o_proj.weight).reshape(self.d, H, hd).permute(1, 0, 2)
            return HeadGroup(l, "full", H, hd, a.o_proj, Wv.contiguous(), Wo.contiguous(), False)
        a = b.linear_attn
        H, hd = a.num_v_heads, a.head_v_dim
        W = f(a.in_proj_qkv.weight)                                        # rows: q (key_dim), k (key_dim), v (value_dim)
        Wv = W[2 * a.key_dim: 2 * a.key_dim + a.value_dim].reshape(H, hd, self.d) * g_in[None, None]
        Wo = f(a.out_proj.weight).reshape(self.d, H, hd).permute(1, 0, 2)
        return HeadGroup(l, "linear", H, hd, a.out_proj, Wv.contiguous(), Wo.contiguous(), True)

    def head_kind(self, l: int) -> str:
        if self.family == "gpt2":
            return "gpt2"
        return "full" if "full" in str(self.layer_types[l]) else "linear"

    def head_layout(self, l: int) -> tuple[nn.Module, int, int]:
        """(module whose input holds the per-head outputs, n_heads, head_dim) without building OV factors."""
        b = self.blocks[l]
        if self.family == "gpt2":
            return b.attn.c_proj, self.cfg.n_head, self.d // self.cfg.n_head
        if "full" in str(self.layer_types[l]):
            return b.self_attn.o_proj, self.cfg.num_attention_heads, self.cfg.head_dim
        return b.linear_attn.out_proj, b.linear_attn.num_v_heads, b.linear_attn.head_v_dim

    # ---- lens ----------------------------------------------------------------------------------
    def J(self, l: int) -> torch.Tensor:
        """J_l. The final layer has no fitted J (it is the fitting target): the identity, as in
        consulted-bridges' JLens (layers without a J_l use the plain logit-lens direction)."""
        if l not in self.lens.jacobians and l == self.n_layers - 1:
            return torch.eye(self.d, device=self.device)
        return self.lens.jacobians[l].to(self.device).float()

    def lens_vectors(self, l: int, token_ids) -> torch.Tensor:
        """[K, d] unit J-lens vectors v_t = J_l^T (g * W_U[t]) (for a LayerNorm final norm, with the
        centering projection applied to g * W_U[t]; GPT-2 development only)."""
        ids = torch.as_tensor(token_ids, device=self.device)
        u = self.W_U[ids].float() * self.g_final[None]
        if isinstance(self.final_norm, nn.LayerNorm):   # LayerNorm centres its input: J^T P_c (g * W_U[t])
            u = u - u.mean(-1, keepdim=True)
        v = u @ self.J(l)                                                  # rows: (J^T u)^T
        return v / v.norm(dim=-1, keepdim=True)

    def lens_logits(self, h: torch.Tensor, l: int) -> torch.Tensor:
        """Lens readout of residuals h [N, d] at layer l (final norm and unembedding, as jlens does)."""
        x = h.float() @ self.J(l).T
        return self.model.get_output_embeddings()(self.final_norm(x.to(self.W_U.dtype))).float()

    def direction_logits(self, u: torch.Tensor, l: int) -> torch.Tensor:
        """Lens logits of a direction u [N, d] at layer l, up to a positive scale per row (the final
        norm's 1/rms is dropped): W_U (g * J_l u). Ranks are those of the lens readout."""
        x = u.float() @ self.J(l).T
        if isinstance(self.final_norm, nn.LayerNorm):
            x = x - x.mean(-1, keepdim=True)
        x = x * self.g_final[None]
        if getattr(self, "_W_Uf", None) is None:
            self._W_Uf = self.W_U.float()
        return x @ self._W_Uf.T
