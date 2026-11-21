"""Carriers of a bridge: attribution of the bridge's lens coordinate to heads and MLP neurons, and
the causal checks on them."""
from __future__ import annotations

import random
from contextlib import ExitStack

import numpy as np
import torch

from .arch import Arch
from .bridges import answer_prob, chat, encode, positions_from, probe_tokens, rel_change
from .hooks import zeroed


def prompt(arch: Arch, q: dict, which: str = "user"):
    text = chat(arch.tok, q[which])
    return text, len(encode(arch.tok, text))


def bridge_vector(arch: Arch, q: dict, layer: int) -> torch.Tensor:
    """Unit lens direction of the bridge (first piece of its first word) at `layer`."""
    return arch.lens_vectors(layer, probe_tokens(arch.tok, q["bridge"][0])[:1])[0]


def attribute(arch: Arch, text: str, layer: int, v: torch.Tensor) -> dict:
    """Gradient x output of the target <v, h_layer[last]> for every head and MLP neuron in layers 0..layer,
    summed over positions. Returns {("head", l, h): a, ("neuron", l, i): a}."""
    a = arch
    ids = torch.tensor([encode(a.tok, text)], device=a.device)
    store, hs = {}, []
    for l in range(layer + 1):
        mod, H, hd = a.head_layout(l)

        def hpre(_m, args, l=l):
            x = args[0]
            x.retain_grad()
            store[("head", l)] = x
        hs.append(mod.register_forward_pre_hook(hpre))

        def npre(_m, args, l=l):
            x = args[0]
            x.retain_grad()
            store[("neuron", l)] = x
        hs.append(a.neuron_module(l).register_forward_pre_hook(npre))
    res = {}

    def rhook(_m, _i, o):
        res["h"] = o[0] if isinstance(o, tuple) else o
    hs.append(a.blocks[layer].register_forward_hook(rhook))
    try:
        with torch.enable_grad():
            emb = a.embed(ids).detach().requires_grad_(True)
            a.model(inputs_embeds=emb)
            T = res["h"][0, -1].float() @ v.float()
            T.backward()
    finally:
        for h in hs:
            h.remove()
    out = {}
    for (kind, l), x in store.items():
        g = (x * x.grad)[0].float().sum(0)                        # [width]
        if kind == "head":
            _, H, hd = a.head_layout(l)
            for h, s in enumerate(g.reshape(H, hd).sum(-1).tolist()):
                out[("head", l, h)] = s
        else:
            for i, s in enumerate(g.tolist()):
                out[("neuron", l, i)] = s
    return dict(attr=out, target=float(T))


def top_set(attr: dict, n_heads: int, n_neurons: int) -> list:
    heads = sorted((k for k in attr if k[0] == "head"), key=lambda k: -attr[k])[:n_heads]
    neurons = sorted((k for k in attr if k[0] == "neuron"), key=lambda k: -attr[k])[:n_neurons]
    return heads + neurons


def per_layer(components) -> dict:
    out = {}
    for c in components:
        out.setdefault((c[0], c[1]), []).append(c[2])
    return out


def universe(arch: Arch, kind: str, l: int) -> int:
    return arch.head_layout(l)[1] if kind == "head" else arch.n_neurons(l)


def matched_random(arch: Arch, components, rng: random.Random, exclude=()) -> list:
    """A random set with the same number of heads and neurons per layer, avoiding `exclude`."""
    ex = per_layer(exclude)
    out = []
    for (kind, l), idx in sorted(per_layer(components).items()):
        avoid = set(ex.get((kind, l), [])) | set(idx)
        pool = [i for i in range(universe(arch, kind, l)) if i not in avoid]
        k = len(idx)
        if len(pool) < k:
            pool = [i for i in range(universe(arch, kind, l)) if i not in set(ex.get((kind, l), []))]
        out += [(kind, l, i) for i in rng.sample(pool, k)]
    return out


def zero_ctx(arch: Arch, components):
    """Zero the components at every prompt position (answer tokens appended for scoring are left alone)."""
    return lambda n: zeroed(arch, components, positions=list(range(n)))


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else float("nan")


def null_jaccard(arch: Arch, a, b, rng: random.Random, n: int = 1000, kinds=("head", "neuron")) -> np.ndarray:
    """Jaccard(a, b') with b' = b with its components relabelled at random within each layer."""
    a = [c for c in a if c[0] in kinds]
    b = [c for c in b if c[0] in kinds]
    out = []
    for _ in range(n):
        bp = []
        for (kind, l), idx in per_layer(b).items():
            bp += [(kind, l, i) for i in rng.sample(range(universe(arch, kind, l)), len(idx))]
        out.append(jaccard(a, bp))
    return np.array(out)
