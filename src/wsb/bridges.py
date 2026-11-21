"""The consulted-bridges measurement, copied so the saved scores can be reproduced here.

Copied (re-written into this module, not imported) from
  pete-finesse/consulted-bridges @ 3ef72b3c03b389254a37d5aec7d77d315ad6ab1e
    src/consulted_bridges/scorecard.py      Card.P (P summed over written forms "{}" and "**{}"), Card.drop,
                                            the 6-layer windows every 3 layers, edits "from:<q_start>"
    src/consulted_bridges/interventions.py  directions() ("@w" = raw first token), _apply("ablate"),
                                            answer_probs() / _scored() (teacher-forced, right padding)
    src/consulted_bridges/text.py           chat(), resolve_positions("from:...")
and from its pinned dependency ziangni-sys/silent-dissent @ fe78a9f9240efd334b9c3482e08b2c9c028ace18 (MIT)
    silent_dissent/prompts.py render()      chat template + prefill, Qwen thinking off
    silent_dissent/entity_facts.py probe_tokens(), STOPWORDS
    silent_dissent/lenses.py JLens.direction  J_l^T (g * W_U[t])
"""
from __future__ import annotations

import re
from contextlib import nullcontext

import numpy as np
import torch

from .arch import Arch
from .hooks import capture_residuals, residual_edits

FORMATS = ("{}", "**{}")
STOPWORDS = {
    "the", "of", "a", "an", "and", "de", "del", "della", "di", "da", "van", "von", "der", "den", "la", "le",
    "el", "al", "bin", "ibn", "y", "du", "des", "st", "saint", "sir", "jr", "sr", "city", "university", "college",
    "inc", "ltd", "company", "corporation", "co", "group", "games", "studios", "studio", "entertainment",
    "software", "interactive", "republic", "kingdom", "new", "north", "south", "east", "west",
}


def chat(tok, user: str, prefill: str = "") -> str:
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        return text + prefill
    return user + prefill        # GPT-2 (development only): no chat template


def encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def positions_from(tok, text: str, sub: str) -> list[int]:
    """From the first token of the last occurrence of `sub` to the end of the prompt."""
    n = len(encode(tok, text))
    at = text.rfind(sub)
    if at < 0:
        raise ValueError(f"{sub!r} not in the prompt")
    offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    hit = [i for i, (a, b) in enumerate(offs) if a < at + len(sub) and b > at]
    return list(range(hit[0], n))


def probe_tokens(tok, name: str) -> list[int]:
    words = [w for w in re.findall(r"[^\W_]+(?:['’][^\W_]+)?", name) if w.lower() not in STOPWORDS and len(w) >= 3]
    ids = []
    for w in words:
        t = tok(" " + w, add_special_tokens=False)["input_ids"]
        if t and t[0] not in ids:
            ids.append(t[0])
    return ids or tok(" " + name, add_special_tokens=False)["input_ids"][:1]


def word_token_ids(tok, w: str) -> list[int]:
    """'@S' = the raw first token of 'S'; any other word = its probe tokens (first piece of ' <word>')."""
    if w.startswith("@"):
        return tok(w[1:], add_special_tokens=False)["input_ids"][:1]
    return probe_tokens(tok, w)


def word_dirs(arch: Arch, words: list[str], layer: int) -> torch.Tensor:
    """All unit piece directions of the words at `layer`, stacked [k, d] (the span removed by 'ablate')."""
    ids = [t for w in words for t in word_token_ids(arch.tok, w)]
    return arch.lens_vectors(layer, ids)


def single_token(tok, w: str) -> bool:
    return len(tok(" " + w, add_special_tokens=False)["input_ids"]) == 1


def ablate_fn(D: torch.Tensor):
    Q, _ = torch.linalg.qr(D.T)
    return lambda H: H - (H @ Q) @ Q.T


def remove_words(arch: Arch, words: list[str], layers, positions):
    """Edits removing the span of the words' lens directions at each layer (scorecard 'ablate')."""
    return [(l, positions, ablate_fn(word_dirs(arch, words, l))) for l in layers]


def windows(n_layers: int) -> list[list[int]]:
    """The scorecard's windows: 6 layers, every 3 layers (32 layers: L0-5, L3-8, ..., L27-31)."""
    f = n_layers / 32
    sc = lambda x: max(1, round(x * f))  # noqa: E731
    return [list(range(s, min(s + sc(6), n_layers))) for s in range(0, n_layers - sc(3), sc(3))]


@torch.no_grad()
def answer_prob(arch: Arch, text: str, forms: list[str], ctx=None, target=None, formats=FORMATS):
    """P(answer) = sum over forms x formats of the teacher-forced probability of the whole written form.
    ctx: a context manager (or a function of the prompt length returning one) active during the pass.
    target: optional (layer, unit vector) -> also return <v, h> at the last prompt position, after that layer."""
    tok = arch.tok
    prompt = encode(tok, text)
    n = len(prompt)
    seqs = [encode(tok, f.format(c.strip())) for c in forms for f in formats]
    rows = [prompt + s for s in seqs]
    L = max(len(r) for r in rows)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.tensor([r + [pad] * (L - len(r)) for r in rows], device=arch.device)
    mask = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in rows], device=arch.device)
    c = ctx(n) if callable(ctx) else (ctx or nullcontext())
    store = {}
    cap = capture_residuals(arch, [target[0]], store) if target is not None else nullcontext()
    with c, cap:
        logp = arch.model(input_ids=ids, attention_mask=mask).logits.float().log_softmax(-1)
    p = 0.0
    for i, s in enumerate(seqs):
        p += float(np.exp(sum(float(logp[i, n - 1 + j, t]) for j, t in enumerate(s))))
    if target is None:
        return p
    t = float(store[target[0]][0, n - 1].float() @ target[1].float())
    return p, t


def drop(base: float, p: float) -> float:
    """The scorecard's drop: max(0, 1 - p / base)."""
    return max(0.0, 1 - p / base) if base > 0 else 0.0


def rel_change(base: float, x: float) -> float:
    """Unclamped 1 - x / base (used for carrier tests, where controls can raise P)."""
    return 1 - x / base if base != 0 else float("nan")


def with_edits(arch, edits):
    return lambda n: residual_edits(arch, edits)
