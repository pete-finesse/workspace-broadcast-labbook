"""Fit a bridge direction from behaviour: the unit vector u whose removal at one layer, at the edit positions,
lowers P(answer) most while changing the model's other next-token predictions least.

  loss(u) = log P(answer | h <- h - (h.u)u)  +  lambda * (KL_prompt + KL_wiki)

KL_prompt: mean KL(clean || edited) of the next-token distributions at the prompt positions the edit can
change, the answer position excluded. KL_wiki: the same over every position of fixed WikiText passages, with
the edit at every position.
"""
from __future__ import annotations

import time

import torch

from .arch import Arch
from .bridges import FORMATS, encode
from .hooks import residual_edits


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def answer_batch(arch: Arch, text: str, forms, formats=FORMATS):
    tok = arch.tok
    prompt = encode(tok, text)
    n = len(prompt)
    seqs = [encode(tok, f.format(c.strip())) for c in forms for f in formats]
    rows = [prompt + s for s in seqs]
    L = max(len(r) for r in rows)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.tensor([r + [pad] * (L - len(r)) for r in rows], device=arch.device)
    mask = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in rows], device=arch.device)
    return ids, mask, seqs, n


def log_p_answer(logp: torch.Tensor, seqs, n: int) -> torch.Tensor:
    """log of P(answer) = sum over rows of the teacher-forced probability of the row's written form."""
    rows = [sum(logp[i, n - 1 + j, t] for j, t in enumerate(s)) for i, s in enumerate(seqs)]
    return torch.logsumexp(torch.stack(rows), 0)


def project_out(holder):
    return lambda H: H - (H @ holder["u"])[:, None] * holder["u"][None]


def kl(clean_logp: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """Mean over leading dims of KL(clean || edited); both log-probabilities [..., V]."""
    c = clean_logp.float()
    return (c.exp() * (c - logp)).sum(-1).mean()


class Objective:
    def __init__(self, arch: Arch, text: str, forms, positions, layer: int, wiki: torch.Tensor,
                 wiki_clean: torch.Tensor, lam: float, chunk: int):
        self.a, self.layer, self.pos, self.lam, self.chunk = arch, layer, list(positions), lam, chunk
        self.ids, self.mask, self.seqs, self.n = answer_batch(arch, text, forms)
        self.kl_pos = list(range(self.pos[0], self.n - 1))
        self.wiki, self.wiki_clean = wiki, wiki_clean
        with torch.no_grad():
            lp = arch.model(input_ids=self.ids[:1, :self.n]).logits.float().log_softmax(-1)
        self.prompt_clean = lp[0, self.kl_pos]
        self.wiki_pos = list(range(wiki.shape[1]))

    def _prompt(self, holder):
        with residual_edits(self.a, [(self.layer, self.pos, project_out(holder))]):
            lp = self.a.model(input_ids=self.ids, attention_mask=self.mask).logits.float().log_softmax(-1)
        lpa = log_p_answer(lp, self.seqs, self.n)
        klp = kl(self.prompt_clean, lp[0, self.kl_pos]) if self.kl_pos else lp.new_zeros(())
        return lpa, klp

    def _wiki_chunk(self, holder, i):
        x = self.wiki[i:i + self.chunk]
        with residual_edits(self.a, [(self.layer, self.wiki_pos, project_out(holder))]):
            lp = self.a.model(input_ids=x).logits.float().log_softmax(-1)
        return kl(self.wiki_clean[i:i + self.chunk], lp)

    def step(self, w: torch.Tensor):
        """Backward of the whole objective into w.grad (accumulated over chunks); returns the parts."""
        holder = {}
        holder["u"] = unit(w)
        lpa, klp = self._prompt(holder)
        (lpa + self.lam * klp).backward()
        kw, N = 0.0, len(self.wiki)
        for i in range(0, N, self.chunk):
            holder = {"u": unit(w)}
            k = self._wiki_chunk(holder, i) * (min(self.chunk, N - i) / N)
            (self.lam * k).backward()
            kw += float(k)
        return float(lpa), float(klp), kw

    @torch.no_grad()
    def value(self, u: torch.Tensor):
        holder = {"u": unit(u.float())}
        lpa, klp = self._prompt(holder)
        N = len(self.wiki)
        kw = sum(float(self._wiki_chunk(holder, i)) * (min(self.chunk, N - i) / N) for i in range(0, N, self.chunk))
        return dict(log_p=float(lpa), kl_prompt=float(klp), kl_wiki=kw,
                    objective=float(lpa) + self.lam * (float(klp) + kw))


def fit(obj: Objective, init: torch.Tensor, lr: float, steps: int, log=None, tf32: bool = True):
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        w = unit(init.detach().float().clone()).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        t0 = time.time()
        trace = []
        for s in range(steps):
            opt.zero_grad()
            lpa, klp, kw = obj.step(w)
            opt.step()
            if s % 25 == 0 or s == steps - 1:
                trace.append(dict(step=s, log_p=lpa, kl_prompt=klp, kl_wiki=kw))
                if log:
                    log(f"  step {s} logP {lpa:.3f} KLp {klp:.4f} KLw {kw:.4f} ({time.time() - t0:.0f}s)")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    return unit(w.detach()), trace
