"""Swap tracing: run a prompt clean (A) and with the bridge's lens component moved onto a partner (B), record
every component's value in both runs, and patch values between the runs in batches.

The move edit is consulted-bridges' `move` (pete-finesse/consulted-bridges @ 3ef72b3c03b389254a37d5aec7d77d315ad6ab1e,
src/consulted_bridges/interventions.py _apply): h <- h + (h.a)(b - a), with a and b the normalised mean of the
source and target words' unit piece directions at that layer.

Components are keyed (kind, layer, index, position):
  "head"    the head's slice of the output projection's input (softmax heads after the gate; gated-delta heads
            after the gated norm), index = head
  "mlp"     the MLP block's output, index = -1
  "neuron"  the down projection's input, index = neuron
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager

import torch

from .arch import Arch
from .bridges import encode, word_dirs
from .hooks import residual_edits


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def move_dir(arch: Arch, word: str, layer: int) -> torch.Tensor:
    return unit(word_dirs(arch, [word], layer).mean(0))


def move_edits(arch: Arch, src: str, dst: str, layers, positions):
    out = []
    for l in layers:
        a, b = move_dir(arch, src, l), move_dir(arch, dst, l)
        out.append((l, list(positions), lambda H, a=a, b=b: H + (H @ a)[:, None] * (b - a)[None]))
    return out


def token_ids_of(arch: Arch, word: str, layer: int = None):
    return arch.tok(word, add_special_tokens=False)["input_ids"][:1]


class Prompt:
    def __init__(self, arch: Arch, text: str):
        self.a, self.text = arch, text
        self.ids = encode(arch.tok, text)
        self.n = len(self.ids)

    def positions_of(self, phrase: str, last: bool = True):
        """Token positions overlapping the (last) occurrence of `phrase`."""
        at = self.text.rfind(phrase) if last else self.text.find(phrase)
        if at < 0:
            raise ValueError(f"{phrase!r} not in the prompt")
        offs = self.a.tok(self.text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return [i for i, (s, e) in enumerate(offs) if s < at + len(phrase) and e > at]


def _mods(arch: Arch, l: int):
    return dict(head=arch.head_layout(l)[0], neuron=arch.neuron_module(l), mlp=arch.blocks[l].mlp)


@torch.no_grad()
def record(arch: Arch, prompt: Prompt, edits=(), attn=False):
    """One run of the prompt. Returns dict with logits at the last position, and per layer the head-output
    input Z[l] [T, H*hd], neuron activations N[l] [T, n], MLP outputs M[l] [T, d]; with attn=True also the
    softmax layers' attention weights A[l] [H, T, T], values V[l] [T, KV, hd] and gates G[l] [T, H, hd]."""
    a = arch
    rec = dict(Z={}, N={}, M={}, A={}, V={}, G={})
    hs = []
    from .carriers import _attn_parts
    for l in range(a.n_layers):
        m = _mods(a, l)
        hs.append(m["head"].register_forward_pre_hook(lambda _m, args, l=l: rec["Z"].__setitem__(l, args[0][0].float().clone())))
        hs.append(m["neuron"].register_forward_pre_hook(lambda _m, args, l=l: rec["N"].__setitem__(l, args[0][0].float().clone())))
        hs.append(m["mlp"].register_forward_hook(lambda _m, _i, o, l=l: rec["M"].__setitem__(l, o[0].float().clone())))
        if attn and a.head_kind(l) in ("full", "gpt2"):
            att, vmod, vsl, qmod, gsl = _attn_parts(a, l)
            hs.append(att.register_forward_hook(lambda _m, _i, o, l=l: rec["A"].__setitem__(l, o[1][0].float())))
            hs.append(vmod.register_forward_hook(lambda _m, _i, o, l=l, f=vsl: rec["V"].__setitem__(l, f(o)[0].float())))
            if gsl is not None:
                hs.append(qmod.register_forward_hook(
                    lambda _m, _i, o, l=l, f=gsl: rec["G"].__setitem__(l, torch.sigmoid(f(o))[0].float())))
    try:
        with residual_edits(a, list(edits)):
            lg = a.model(input_ids=torch.tensor([prompt.ids], device=a.device)).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
    rec["logits"] = lg
    return rec


def head_slice(arch: Arch, l: int, h: int):
    _, H, hd = arch.head_layout(l)
    return slice(h * hd, (h + 1) * hd)


@contextmanager
def patched(arch: Arch, rows, sources: list, T: int):
    """Batch patching. rows: list (one per batch row) of lists of (kind, layer, index, position, src) where
    src indexes `sources` (a list of `record` dicts). The row's value for that component and position is
    replaced by the source's value."""
    R = len(rows)
    need = defaultdict(list)                      # (kind, layer) -> [(row, index, position, src)]
    for r, items in enumerate(rows):
        for kind, l, i, p, s in items:
            need[(kind, l)].append((r, i, p, s))
    with ExitStack() as st:
        for (kind, l), items in need.items():
            key = dict(head="Z", neuron="N", mlp="M")[kind]
            width = sources[0][key][l].shape[-1]
            dev = sources[0][key][l].device
            mask = torch.zeros(R, T, width, dtype=torch.bool, device=dev)
            val = torch.zeros(R, T, width, device=dev)
            for r, i, p, s in items:
                sl = head_slice(arch, l, i) if kind == "head" else (slice(None) if kind == "mlp" else slice(i, i + 1))
                mask[r, p, sl] = True
                val[r, p, sl] = sources[s][key][l][p, sl]
            mod = _mods(arch, l)[kind]
            if kind == "mlp":
                def fwd(_m, _i, o, mask=mask, val=val):
                    x = o
                    return torch.where(mask, val.to(x.dtype), x)
                h = mod.register_forward_hook(fwd)
            else:
                def pre(_m, args, mask=mask, val=val):
                    x = args[0]
                    return (torch.where(mask, val.to(x.dtype), x),) + tuple(args[1:])
                h = mod.register_forward_pre_hook(pre)
            st.callback(h.remove)
        yield


@torch.no_grad()
def batch_ld(arch: Arch, prompt: Prompt, rows, sources, edits, t_exp: int, t_orig: int, batch: int = 64):
    """LD = logit(t_exp) - logit(t_orig) at the last position, for each row of patches (run with `edits`)."""
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        ids = torch.tensor([prompt.ids] * len(chunk), device=arch.device)
        with residual_edits(arch, list(edits)), patched(arch, chunk, sources, prompt.n):
            lg = arch.model(input_ids=ids).logits[:, -1].float()
        out += (lg[:, t_exp] - lg[:, t_orig]).tolist()
    return out


def neuron_attribution(arch: Arch, prompt: Prompt, A: dict, B: dict, t_exp: int, t_orig: int, layers, positions):
    """grad of LD in run A w.r.t. neuron activations, times (a_B - a_A). Returns {(layer, i, p): value}."""
    a = arch
    store, hs = {}, []
    for l in layers:
        def pre(_m, args, l=l):
            x = args[0]
            x.retain_grad()
            store[l] = x
        hs.append(a.neuron_module(l).register_forward_pre_hook(pre))
    try:
        with torch.enable_grad():
            emb = a.embed(torch.tensor([prompt.ids], device=a.device)).detach().requires_grad_(True)
            lg = a.model(inputs_embeds=emb).logits[0, -1].float()
            (lg[t_exp] - lg[t_orig]).backward()
    finally:
        for h in hs:
            h.remove()
    out = {}
    P = torch.tensor(positions, device=a.device)
    for l in layers:
        g = store[l].grad[0].float()[P]                       # [p, n]
        d = (B["N"][l] - A["N"][l])[P]
        v = g * d
        out[l] = v                                            # [len(positions), n]
    return out


def relay_share(arch: Arch, A: dict, B: dict, l: int, h: int, p: int, swapped) -> float:
    """Share of a softmax head's delta at position p that comes from source positions in `swapped`."""
    _, H, hd = arch.head_layout(l)
    rep = H // A["V"][l].shape[1]
    gA = A["G"][l][p, h] if l in A["G"] and len(A["G"]) else torch.ones(hd, device=A["V"][l].device)
    gB = B["G"][l][p, h] if l in B["G"] and len(B["G"]) else torch.ones(hd, device=B["V"][l].device)
    cA = gA[None] * A["A"][l][h, p][:, None] * A["V"][l][:, h // rep]      # [T, hd]
    cB = gB[None] * B["A"][l][h, p][:, None] * B["V"][l][:, h // rep]
    c = cB - cA
    dz = c.sum(0)
    sw = [s for s in swapped if s <= p]
    if float(dz @ dz) == 0:
        return float("nan")
    return float(c[sw].sum(0) @ dz / (dz @ dz)) if sw else 0.0


# ---- two targets: the answer (LD at the last position) and content (residual . d at readout positions) ----

@torch.no_grad()
def record2(arch: Arch, prompt: Prompt, edits=(), attn=False, resid_layers=(), mlp_in=False):
    """As `record`, plus R[l] = the residual after block l (after any edit at l) for l in resid_layers, and
    with mlp_in=True I[l] = the residual each MLP reads (its pre-norm's input)."""
    a = arch
    with ExitStack() as st:
        st.enter_context(residual_edits(a, list(edits)))
        rec = dict(R={}, I={})
        hs = []
        for l in resid_layers:
            hs.append(a.blocks[l].register_forward_hook(
                lambda _m, _i, o, l=l: rec["R"].__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0].float().clone())))
        if mlp_in:
            for l in range(a.n_layers):
                hs.append(a.mlp_in_norm(l).register_forward_pre_hook(
                    lambda _m, args, l=l: rec["I"].__setitem__(l, args[0][0].float().clone())))
        try:
            base = record(a, prompt, (), attn)
        finally:
            for h in hs:
                h.remove()
    base.update(rec)
    return base


@torch.no_grad()
def batch_targets(arch: Arch, prompt: Prompt, rows, sources, edits, t_exp: int, t_orig: int, layer: int, d,
                  positions, batch: int = 128):
    """For each row of patches: LD at the last position, and <h_layer[p], d> at each p in positions."""
    lds, cs = [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        ids = torch.tensor([prompt.ids] * len(chunk), device=arch.device)
        store = {}
        with residual_edits(arch, list(edits)), patched(arch, chunk, sources, prompt.n):
            h = arch.blocks[layer].register_forward_hook(
                lambda _m, _i, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[:, positions].float()))
            try:
                lg = arch.model(input_ids=ids).logits[:, -1].float()
            finally:
                h.remove()
        lds += (lg[:, t_exp] - lg[:, t_orig]).tolist()
        cs += (store["h"] @ d.float()).tolist()
    return lds, cs


def attribution2(arch: Arch, prompt: Prompt, A: dict, B: dict, t_exp: int, t_orig: int, layer: int, d, positions):
    """Gradient (in run A) x (B - A) for both targets: LD, and sum_p <h_layer[p], d>.
    Returns {target: dict(head={l: [T, H]}, mlp={l: [T]}, neuron={l: [T, n]})}."""
    a = arch
    store, hs = {}, []
    for l in range(a.n_layers):
        m = _mods(a, l)

        def pre(_m, args, key):
            x = args[0]
            x.retain_grad()
            store[key] = x
        hs.append(m["head"].register_forward_pre_hook(lambda _m, args, l=l: pre(_m, args, ("Z", l))))
        hs.append(m["neuron"].register_forward_pre_hook(lambda _m, args, l=l: pre(_m, args, ("N", l))))

        def post(_m, _i, o, l=l):
            o.retain_grad()
            store[("M", l)] = o
        hs.append(m["mlp"].register_forward_hook(post))
    res = {}
    hs.append(a.blocks[layer].register_forward_hook(
        lambda _m, _i, o: res.__setitem__("h", o[0] if isinstance(o, tuple) else o)))
    out = {}
    try:
        with torch.enable_grad():
            emb = a.embed(torch.tensor([prompt.ids], device=a.device)).detach().requires_grad_(True)
            lg = a.model(inputs_embeds=emb).logits[0, -1].float()
            targets = dict(A=lg[t_exp] - lg[t_orig], C=(res["h"][0, positions].float() @ d.float()).sum())
            for ti, (name, T) in enumerate(targets.items()):
                for x in store.values():
                    if x.grad is not None:
                        x.grad = None
                T.backward(retain_graph=ti == 0)
                o = dict(head={}, mlp={}, neuron={})
                for (kind, l), x in store.items():
                    g = x.grad[0].float() if x.grad is not None else torch.zeros_like(x[0], dtype=torch.float)
                    if kind == "Z":
                        _, H, hd = a.head_layout(l)
                        o["head"][l] = (g * (B["Z"][l] - A["Z"][l])).reshape(-1, H, hd).sum(-1)
                    elif kind == "N":
                        o["neuron"][l] = g * (B["N"][l] - A["N"][l])
                    else:
                        o["mlp"][l] = (g * (B["M"][l] - A["M"][l])).sum(-1)
                out[name] = o
    finally:
        for h in hs:
            h.remove()
    return out


def head_split(arch: Arch, A: dict, B: dict, l: int, h: int, p: int, clue):
    """A softmax head's delta at position p, split into values changing, attention changing and gate changing,
    each as its projection share on the delta; and the share from source positions in `clue`."""
    _, H, hd = arch.head_layout(l)
    rep = H // A["V"][l].shape[1]
    one = torch.ones(hd, device=A["V"][l].device)
    gA = A["G"][l][p, h] if l in A["G"] else one
    gB = B["G"][l][p, h] if l in B["G"] else one
    aA, aB = A["A"][l][h, p], B["A"][l][h, p]                      # [T]
    vA, vB = A["V"][l][:, h // rep], B["V"][l][:, h // rep]        # [T, hd]
    zA = gA * (aA[:, None] * vA).sum(0)
    zB = gB * (aB[:, None] * vB).sum(0)
    dz = zB - zA
    nn_ = float(dz @ dz)
    if nn_ == 0:
        return dict(values=float("nan"), attention=float("nan"), gate=float("nan"), clue=float("nan"))
    val = gA * (aA[:, None] * (vB - vA)).sum(0)
    att = gA * ((aB - aA)[:, None] * vB).sum(0)
    gat = (gB - gA) * (aB[:, None] * vB).sum(0)
    per = gB[None] * aB[:, None] * vB - gA[None] * aA[:, None] * vA  # per source position
    cl = [s for s in clue if s <= p]
    return dict(values=float(val @ dz) / nn_, attention=float(att @ dz) / nn_, gate=float(gat @ dz) / nn_,
                clue=float(per[cl].sum(0) @ dz) / nn_ if cl else 0.0)
