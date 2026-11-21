"""Forward hooks: zero chosen heads and MLP neurons, remove lens directions from the residual, and
capture residuals.

Components are named as tuples:  ("head", layer, h)  and  ("neuron", layer, i).
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager

import torch

from .arch import Arch


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def _replace(o, x):
    return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x


@contextmanager
def zeroed(arch: Arch, components, positions=None):
    """Zero the outputs of heads (their slice of the output projection's input) and neurons (their
    activation at the MLP output projection's input). positions: None = every position, else a list
    of absolute positions (positions beyond the sequence are ignored)."""
    heads, neurons = defaultdict(list), defaultdict(list)
    for c in components:
        (heads if c[0] == "head" else neurons)[c[1]].append(c[2])
    with ExitStack() as st:
        for l, hs in heads.items():
            mod, H, hd = arch.head_layout(l)
            idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in sorted(set(hs))])
            st.enter_context(_zero_input(mod, idx, positions))
        for l, ns in neurons.items():
            idx = torch.tensor(sorted(set(ns)))
            st.enter_context(_zero_input(arch.neuron_module(l), idx, positions))
        yield


@contextmanager
def replaced(arch: Arch, components, means: dict, positions=None):
    """Mean-ablation: set the components' outputs (as in `zeroed`) to their mean values.
    means[("head", l)] = [n_heads * head_dim] mean of the output projection's input at layer l;
    means[("neuron", l)] = [n_neurons] mean activation. None in place of `means` = zero-ablation."""
    if means is None:
        with zeroed(arch, components, positions):
            yield
        return
    heads, neurons = defaultdict(list), defaultdict(list)
    for c in components:
        (heads if c[0] == "head" else neurons)[c[1]].append(c[2])
    with ExitStack() as st:
        for l, hs in heads.items():
            mod, H, hd = arch.head_layout(l)
            idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in sorted(set(hs))])
            st.enter_context(_zero_input(mod, idx, positions, means[("head", l)][idx]))
        for l, ns in neurons.items():
            idx = torch.tensor(sorted(set(ns)))
            st.enter_context(_zero_input(arch.neuron_module(l), idx, positions, means[("neuron", l)][idx]))
        yield


@torch.no_grad()
def component_means(arch: Arch, passages, batch: int = 20) -> dict:
    """Mean over every position of every passage of each layer's head outputs (output projection input)
    and neuron activations (down projection input), float32."""
    sums, n = {}, 0
    hs = []
    for l in range(arch.n_layers):
        for kind, mod in (("head", arch.head_layout(l)[0]), ("neuron", arch.neuron_module(l))):
            def pre(_m, args, key=(kind, l)):
                x = args[0].float().sum((0, 1))
                sums[key] = sums[key] + x if key in sums else x
            hs.append(mod.register_forward_pre_hook(pre))
    try:
        for i in range(0, len(passages), batch):
            ids = torch.tensor(passages[i:i + batch], device=arch.device)
            arch.model(input_ids=ids)
            n += ids.numel()
    finally:
        for h in hs:
            h.remove()
    return {k: v / n for k, v in sums.items()}


@contextmanager
def _zero_input(mod, idx, positions, value=None):
    def pre(_m, args):
        x = args[0].clone()
        i = idx.to(x.device)
        val = 0 if value is None else value.to(x.device, x.dtype)
        if positions is None:
            x[..., i] = val
        else:
            p = torch.tensor([q for q in positions if q < x.shape[1]], device=x.device, dtype=torch.long)
            if len(p):
                sub = x[:, p]
                sub[..., i] = val
                x[:, p] = sub
        return (x,) + tuple(args[1:])

    h = mod.register_forward_pre_hook(pre)
    try:
        yield
    finally:
        h.remove()


@contextmanager
def capture_residuals(arch: Arch, layers, store: dict, positions=None, detach=True):
    """store[l] = residual after block l, [B, T, d] (or [B, len(positions), d])."""
    hs = []
    for l in layers:
        def hook(_m, _i, o, l=l):
            x = _out(o)
            if positions is not None:
                x = x[:, positions]
            store[l] = x.detach() if detach else x
        hs.append(arch.blocks[l].register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in hs:
            h.remove()


@contextmanager
def capture_mlp_inputs(arch: Arch, layers, store: dict, positions=None):
    """store[l] = the residual the layer-l MLP reads (input of its pre-norm), [B, T, d]."""
    hs = []
    for l in layers:
        def pre(_m, args, l=l):
            x = args[0]
            store[l] = (x if positions is None else x[:, positions]).detach()
        hs.append(arch.mlp_in_norm(l).register_forward_pre_hook(pre))
    try:
        yield store
    finally:
        for h in hs:
            h.remove()


@contextmanager
def residual_edits(arch: Arch, edits):
    """edits: list of (layer, positions, fn) where fn maps the [N, d] float residual rows at those
    positions to edited rows. Applied to the output of block `layer`, in list order."""
    hs = []
    for layer, pos, fn in edits:
        def hook(_m, _i, o, pos=pos, fn=fn):
            x = _out(o).clone()
            idx = [p for p in pos if p < x.shape[1]]
            if idx:
                sel = x[:, idx].float()
                x[:, idx] = fn(sel.reshape(-1, sel.shape[-1])).reshape(sel.shape).to(x.dtype)
            return _replace(o, x)
        hs.append(arch.blocks[layer].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()
