"""Experiment 005: is the bridge forwarded specifically, by kind, generally or indiscriminately? And unasked?
Forward passes only.

  words   resolve the single-token word pools and the clue matrices (tokenizer only)   results/<model>/words_resolved.json
  repro   two of experiment 004's swaps reproduce their W0 Delta C                       results/<model>/repro.json
  v1      the five questions: swap vs five dose-matched control families; natural matrix
  v2      bridge-free prompts: evoked at the clue, present in the answer region, forwarded
  v3      York: one swap, several questions (descriptive)
  summary tables.md

  python run.py --stages words repro v1 v2 v3 summary
candidate_probs and top_answer are copied from experiment 004's run.py; the move edit is consulted-bridges'
move (see src/wsb/swap.py).
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import math
import random
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def rnd(d, n=3):
    return {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


_W = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
NUMW = {str(i + 1): [w, str(i + 1)] for i, w in enumerate(_W)}
NUMW["15"] = ["Fifteen", "15"]
NUM_SPIDER = {"8": ["Eight", "8"], "6": ["Six", "6"], "4": ["Four", "4"], "2": ["Two", "2"], "10": ["Ten", "10"],
              "0": ["Zero", "None", "0", "No"]}
LETTERS = {ch: [ch] for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
FAMILIES = ["same_kind", "out_kind", "random_iso", "random_lens", "on_manifold"]
NONLENS = ["random_iso", "random_lens", "on_manifold"]


# ---- copied from experiment 004 ---------------------------------------------------------------------

@torch.no_grad()
def candidate_probs(c, cands, text, edits=()):
    from wsb.bridges import FORMATS, encode
    from wsb.hooks import residual_edits
    a = c.arch
    prompt = encode(a.tok, text)
    n = len(prompt)
    rows, owner = [], []
    for cand, forms in cands.items():
        for f in forms:
            for fmt in FORMATS:
                rows.append(encode(a.tok, fmt.format(f.strip()) if not f.startswith(" ") else f))
                owner.append(cand)
    L = max(len(r) for r in rows)
    pad = a.tok.pad_token_id if a.tok.pad_token_id is not None else 0
    ids = torch.tensor([prompt + r + [pad] * (L - len(r)) for r in rows], device=a.device)
    mask = torch.tensor([[1] * (n + len(r)) + [0] * (L - len(r)) for r in rows], device=a.device)
    out = collections.defaultdict(float)
    for i in range(0, len(rows), 64):
        with residual_edits(a, list(edits)):
            lp = a.model(input_ids=ids[i:i + 64], attention_mask=mask[i:i + 64]).logits.float().log_softmax(-1)
        for j, r in enumerate(rows[i:i + 64]):
            out[owner[i + j]] += float(np.exp(sum(float(lp[j, n - 1 + t, tok]) for t, tok in enumerate(r))))
    return dict(out)


def top_answer(c, cands, user):
    pr = candidate_probs(c, cands, chat_text(c, user))
    k = max(pr, key=pr.get)
    return k, pr[k]


# ---- prompts ----------------------------------------------------------------------------------------

def chat_text(c, user):
    from wsb.bridges import chat
    return chat(c.arch.tok, user)


class Prompt:
    def __init__(self, c, key, name, user, clue, window, cands, orig, L_read, L_early):
        from wsb.swap import Prompt as SP
        self.key, self.name, self.user = key, name, user
        self.text = chat_text(c, user)
        self.P = SP(c.arch, self.text)
        self.n = self.P.n
        self.clue = self.P.positions_of(clue)
        self.readout = [self.n + o for o in c.cfg["readout_offsets"]]
        self.window = list(window)
        self.cands, self.orig = cands, orig
        self.L_read, self.L_early = L_read, L_early
        self.profile = list(range(min(self.window), L_read + 1))
        k = 4
        inner = [l for l in self.profile if l not in (L_read, L_early)]
        self.raw = sorted({L_read, L_early} | {inner[int(i * (len(inner) - 1) / (k - 1))] for i in range(k)} if inner else {L_read, L_early})
        self.layers = sorted(set(self.profile) | {L_read, L_early})

    def first_tok(self, cand):
        f = self.cands[cand][0]
        return self.P.a.tok(f if f.startswith(" ") else f.strip(), add_special_tokens=False)["input_ids"][0]


@contextmanager
def swap_hooks(arch, layers, pos, a_dirs, b_dirs, store):
    """The move edit h <- h + (h.a)(b - a) at `pos` of batch row 0, recording c = h.a per layer and position."""
    hs = []
    for l in layers:
        def hook(_m, _i, o, l=l):
            x = (o[0] if isinstance(o, tuple) else o).clone()
            h = x[0, pos].float()
            cc = h @ a_dirs[l]
            x[0, pos] = (h + cc[:, None] * (b_dirs[l] - a_dirs[l])[None]).to(x.dtype)
            store[l] = cc.detach()
            return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
        hs.append(arch.blocks[l].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@contextmanager
def inject_hooks(arch, layers, pos, coef, U):
    """Controls: h <- h + coef[l][p] * U[l][r] at `pos`; coef[l] [P] (signed dose |b - a| c), U[l] [R, d]."""
    hs = []
    for l in layers:
        def hook(_m, _i, o, l=l):
            x = (o[0] if isinstance(o, tuple) else o).clone()
            add = coef[l][None, :, None] * U[l][:, None, :]
            x[:, pos] = (x[:, pos].float() + add).to(x.dtype)
            return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
        hs.append(arch.blocks[l].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.no_grad()
def run_rows(c, pr, R, hooks_ctx, t_exp, t_orig):
    """R identical prompt rows under the given hooks; residuals at pr.layers and pr.readout [R, Lc, 3, d], logits."""
    from wsb.hooks import capture_residuals
    a = c.arch
    ids = torch.tensor([pr.P.ids] * R, device=a.device)
    store = {}
    with ExitStack() as st:
        st.enter_context(hooks_ctx)
        st.enter_context(capture_residuals(a, pr.layers, store, positions=pr.readout))
        lg = a.model(input_ids=ids).logits[:, -1].float()
    H = torch.stack([store[l].float() for l in pr.layers], 1)       # [R, Lc, 3, d]
    return H, (lg[:, t_exp] - lg[:, t_orig]), lg[:, t_orig]


def lens_dir(c, word, l):
    from wsb.bridges import probe_tokens
    return c.arch.lens_vectors(l, probe_tokens(c.arch.tok, word)[:1])[0]


def answer_basis(c, pr, expected, l):
    """Orthonormal basis of the answer directions at layer l (all forms of the original and expected answer)."""
    from wsb.bridges import word_dirs
    if expected == pr.orig:
        return None
    words = []
    for cand in (pr.orig, expected):
        for f in pr.cands[cand]:
            words += [f.strip(), "@" + f.strip()]
    D = word_dirs(c.arch, list(dict.fromkeys(words)), l)
    Q, _ = torch.linalg.qr(D.T)
    return Q


def perp(t, Q):
    return t if Q is None else t - (t @ Q) @ Q.T


# ---- context ----------------------------------------------------------------------------------------

class Ctx:
    def __init__(self, model, need_model=True):
        cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.dev = model == "gpt2"
        self.model_name = model
        self.out = HERE / "results" / model
        self.out.mkdir(parents=True, exist_ok=True)
        if self.dev:
            cfg = self.dev_config(cfg)
        self.cfg = cfg
        from wsb.load import load
        log("loading", model)
        self.arch = load(model, cfg["dtype"], "cuda" if torch.cuda.is_available() else "cpu")
        if self.dev:
            caps = {w: [w] for w in [" Paris", " Rome", " Madrid", " Moscow", " Tokyo", " Cairo", " Berlin"]}
            self.Q = {"france": dict(user="The capital of the country of the Eiffel Tower is the city of", bridge=["France"],
                                     hop2="The capital of {} is the city of", bridge_onset=2, answer_onset=9, cands=caps,
                                     orig=" Paris", forms=[" Paris"], answer_dirs=[" Paris"]),
                      "italy": dict(user="The capital of the country of the Colosseum is the city of", bridge=["Italy"],
                                    hop2="The capital of {} is the city of", bridge_onset=2, answer_onset=9, cands=caps,
                                    orig=" Rome", forms=[" Rome"], answer_dirs=[" Rome"])}
        else:
            from wsb.questions import QUESTIONS
            c3 = yaml.safe_load(open(ROOT / "003_swap_tracing" / "config.yaml"))
            self.Q = {}
            for k in cfg["partners"]:
                q = dict(QUESTIONS[k], hop2=c3["partners"][k]["template"],
                         cands=NUM_SPIDER if k == "spider" else NUMW if k == "hockey" else LETTERS)
                q["orig"] = next(cd for cd, forms in q["cands"].items() if q["forms"][0] in forms)
                self.Q[k] = q
        self.qs = list(cfg["partners"])
        self.words = json.load(open(self.out / "words_resolved.json")) if (self.out / "words_resolved.json").exists() else None

    @staticmethod
    def dev_config(cfg):
        cfg = json.loads(json.dumps(cfg))
        cfg["partners"] = {"france": ["Spain", "Russia"], "italy": ["Japan", "Egypt"]}
        cfg["clue"] = {"france": "Eiffel Tower", "italy": "Colosseum"}
        cfg["layers"] = {"france": {"L_read": 8, "L_early": 5}, "italy": {"L_read": 8, "L_early": 5}}
        cfg["n_per_family"] = 6
        cfg["pool_size"] = 5
        cfg["pools"]["same_kind"] = {k: ["Spain", "Japan", "China", "India", "Brazil", "Mexico", "Canada"] for k in ("france", "italy")}
        cfg["pools"]["out_kind"] = {k: ["table", "chair", "apple", "bread", "dog", "cat", "piano"] for k in ("france", "italy")}
        cfg["bridge_free"] = {"france": {"text": "The word Eiffel Tower starts with the letter", "clue": "Eiffel Tower"},
                              "italy": {"text": "The word Colosseum starts with the letter", "clue": "Colosseum"},
                              "matrix": {"france": {"template": "The word {} starts with the letter",
                                                    "clues": [["Eiffel Tower", "France"], ["Kremlin", "Russia"], ["Colosseum", "Italy"]],
                                                    "replacements": []},
                                         "italy": {"template": "The word {} starts with the letter",
                                                   "clues": [["Colosseum", "Italy"], ["Kremlin", "Russia"], ["Louvre", "France"]],
                                                   "replacements": []}}}
        cfg["york_questions"] = {"province": {"text": "The Eiffel Tower is in a country whose language is",
                                              "hop2": "The language of {} is", "answers": [" French", " Spanish", " Russian", " English"]}}
        return cfg

    def main_prompt(self, k):
        q = self.Q[k]
        L = self.cfg["layers"][k]
        return Prompt(self, k, "main", q["user"], self.cfg["clue"][k], range(q["bridge_onset"], q["answer_onset"]),
                      q["cands"], q["orig"], L["L_read"], L["L_early"])

    def j(self, name):
        return json.load(open(self.out / name))


# ---- words ------------------------------------------------------------------------------------------

def stage_words(c: Ctx):
    from wsb.bridges import single_token
    tok, cf = c.arch.tok, c.cfg
    out = dict(same_kind={}, out_kind={}, matrix={})
    for k in c.qs:
        sk = cf["pools"]["same_kind"][k]
        ok = cf["pools"]["out_kind"].get(k, cf["pools"]["out_kind"].get("letter"))
        out["same_kind"][k] = [w for w in sk if single_token(tok, w)][:cf["pool_size"]]
        out["out_kind"][k] = [w for w in ok if single_token(tok, w)][:cf["pool_size"]]
    for k, m in cf["bridge_free"]["matrix"].items():
        rows = [m["clues"][0]]
        reps = list(m["replacements"])
        for clue, br in m["clues"][1:]:
            if single_token(tok, br):
                rows.append([clue, br])
            else:
                while reps:
                    cl2, br2 = reps.pop(0)
                    if single_token(tok, br2):
                        rows.append([cl2, br2, f"replaces {clue} ({br})"])
                        break
        out["matrix"][k] = rows
    jdump(out, c.out / "words_resolved.json")
    log("words", out)


# ---- the readout of one prompt: swaps and dose-matched controls --------------------------------------

def family_dirs(c, pr, k, fam, rng, gen, onm):
    """50 directions of a family: list of dicts {u: {l: [d]}, t: {L: [d]}, s: {L: [d]} or None}."""
    n = c.cfg["n_per_family"]
    a = c.arch
    out = []
    if fam in ("same_kind", "out_kind"):
        pool = c.words[fam][k]
        pairs = [(x, y) for x in pool for y in pool if x != y]
        rng.shuffle(pairs)
        for x, y in pairs[:n]:
            out.append(dict(name=f"{x}->{y}", u={l: unit(lens_dir(c, y, l) - lens_dir(c, x, l)) for l in pr.window},
                            t={L: lens_dir(c, y, L) for L in pr.layers}, s={L: lens_dir(c, x, L) for L in pr.layers}))
    elif fam == "random_iso":
        for j in range(n):
            z = unit(torch.randn(a.d, generator=gen)).to(a.device)
            out.append(dict(name=f"iso{j}", u={l: z for l in pr.window}, t={L: z for L in pr.layers}, s=None))
    elif fam == "random_lens":
        for j in range(n):
            z = torch.randn(a.d, generator=gen).to(a.device)
            out.append(dict(name=f"lens{j}", u={l: unit(z @ a.J(l)) for l in pr.window}, t={L: unit(z @ a.J(L)) for L in pr.layers}, s=None))
    else:
        for j in range(n):
            hx, hy = onm[j]
            out.append(dict(name=f"wiki{j}", u={l: unit(hx[l] - hy[l]) for l in pr.window},
                            t={L: unit(hx[L] - hy[L]) for L in pr.layers}, s=None))
    return out


def on_manifold_pairs(c, n, rng):
    """n pairs of residuals at random positions of experiment 001's passages, at every layer."""
    from wsb.hooks import capture_residuals
    a = c.arch
    if c.dev:
        texts = ["The quick brown fox jumps over the lazy dog near the river bank today.",
                 "In the year of the great flood many people moved to the hills and built new homes."]
        passages = [a.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    else:
        s = json.load(open(ROOT / "001_broadcast_weights" / f"samples_{c.model_name}.json"))
        passages = [p["ids"] for p in s["passages"]]
    picks = [(rng.randrange(len(passages)), None) for _ in range(2 * n)]
    picks = [(i, rng.randrange(1, len(passages[i]))) for i, _ in picks]
    res = []
    with torch.no_grad():
        for i, p in picks:
            st = {}
            with capture_residuals(a, list(range(a.n_layers)), st, positions=[p]):
                a.model(input_ids=torch.tensor([passages[i]], device=a.device))
            res.append({l: st[l][0, 0].float() for l in range(a.n_layers)})
    return [(res[2 * j], res[2 * j + 1]) for j in range(n)]


def read_values(pr, dH, t, s, Q, L):
    """Rule value and companions at layer L for rows of dH [R, 3, d] with target t [R, d], source s [R, d] or None."""
    tp = perp(t, Q)
    val = (dH * tp[:, None]).sum(-1).mean(-1)
    out = dict(value=val)
    if s is not None:
        sp = perp(s, Q)
        out["minus_source"] = -(dH * sp[:, None]).sum(-1).mean(-1)
        dd = unit(t - s)
        out["dC_d"] = (dH * dd[:, None]).sum(-1).mean(-1)
    out["norm"] = dH.norm(dim=-1).mean(-1)
    return out


def readout_prompt(c, pr, partners, bridge, rng, gen, onm, tag, save_raw=True, with_controls=True, read_layers=None):
    """Swaps (arm c) with the partners, and the five control families at each swap's dose. Returns rows."""
    a = c.arch
    read_layers = read_layers or [pr.L_read, pr.L_early]
    t_orig = pr.first_tok(pr.orig)
    with torch.no_grad():
        HA, _, logA = run_rows(c, pr, 1, ExitStack(), t_orig, t_orig)
    li = {l: j for j, l in enumerate(pr.layers)}
    rows, raw = [], dict(swaps={}, controls={})
    swaps = []
    for w, exp in partners:
        a_dirs = {l: unit(lens_mean(c, bridge, l)) for l in pr.window}
        b_dirs = {l: unit(lens_mean(c, w, l)) for l in pr.window}
        store = {}
        te = pr.first_tok(exp)
        HB, ld, lo = run_rows(c, pr, 1, swap_hooks(a, pr.window, pr.clue, a_dirs, b_dirs, store), te, t_orig)
        ldA = float(run_rows(c, pr, 1, ExitStack(), te, t_orig)[1][0])
        dH = HB - HA                                               # [1, Lc, 3, d]
        nba = {l: float((b_dirs[l] - a_dirs[l]).norm()) for l in pr.window}
        coef = {l: store[l] * nba[l] for l in pr.window}           # signed dose per clue position
        dose = float(np.mean([float(coef[l].abs().mean()) for l in pr.window]))
        r = dict(prompt=pr.name, question=pr.key, swap=w, expected=exp, family="swap", direction=f"{bridge}->{w}",
                 dLD=float(ld[0]) - ldA, dlogit_orig=float(lo[0] - logA[0]), dose=dose,
                 dose_by_layer=" ".join(f"{l}:{float(coef[l].abs().mean()):.3f}" for l in pr.window))
        for L in pr.layers:
            Q = answer_basis(c, pr, exp, L)
            v = read_values(pr, dH[:, li[L]], lens_dir(c, w, L)[None], lens_dir(c, bridge, L)[None], Q, L)
            if L in read_layers:
                for kk, x in v.items():
                    r[f"{kk}@{L}"] = float(x[0])
                r[f"per_dose@{L}"] = float(v["value"][0]) / dose
            r[f"prof@{L}"] = float(v["value"][0])
        rows.append(r)
        if save_raw:
            raw["swaps"][w] = {L: dH[0, li[L]].half().cpu() for L in pr.raw}
        swaps.append((w, exp, te, coef, dose, ldA))
        log(tag, pr.key, pr.name, w, rnd({kk: v for kk, v in r.items() if kk.startswith(("value", "per_dose", "dLD"))}))
    if not with_controls:
        return rows, raw
    fams = {f: family_dirs(c, pr, pr.key, f, rng, gen, onm) for f in FAMILIES}
    B = c.cfg["batch"]
    for w, exp, te, coef, dose, ldA in swaps:
        for f, dirs in fams.items():
            for i0 in range(0, len(dirs), B):
                ch = dirs[i0:i0 + B]
                U = {l: torch.stack([x["u"][l] for x in ch]) for l in pr.window}
                H, ld, lo = run_rows(c, pr, len(ch), inject_hooks(a, pr.window, pr.clue, coef, U), te, t_orig)
                dH = H - HA
                vals = {}
                for L in pr.layers:
                    Q = answer_basis(c, pr, exp, L)
                    t = torch.stack([x["t"][L] for x in ch])
                    s = torch.stack([x["s"][L] for x in ch]) if ch[0]["s"] is not None else None
                    vals[L] = read_values(pr, dH[:, li[L]], t, s, Q, L)
                for j, x in enumerate(ch):
                    r = dict(prompt=pr.name, question=pr.key, swap=w, expected=exp, family=f, direction=x["name"],
                             dLD=float(ld[j]) - ldA, dlogit_orig=float(lo[j] - logA[0]), dose=dose)
                    for L in pr.layers:
                        if L in read_layers:
                            for kk, v in vals[L].items():
                                r[f"{kk}@{L}"] = float(v[j])
                            r[f"per_dose@{L}"] = float(vals[L]["value"][j]) / dose
                        r[f"prof@{L}"] = float(vals[L]["value"][j])
                    rows.append(r)
                if save_raw:
                    raw["controls"].setdefault(f, {}).setdefault(w, []).append(
                        {L: dH[:, li[L]].half().cpu() for L in read_layers})
    return rows, raw


def lens_mean(c, word, l):
    """The move edit's direction: the normalised mean of the word's piece directions (consulted-bridges' move)."""
    from wsb.bridges import word_dirs
    return word_dirs(c.arch, [word], l).mean(0)


def summarise(rows, L, key="value"):
    sw = [r[f"{key}@{L}"] for r in rows if r["family"] == "swap" and f"{key}@{L}" in r]
    out = dict(swap=float(np.mean(sw)) if sw else float("nan"), swap_each=sw)
    for f in FAMILIES:
        v = [r[f"{key}@{L}"] for r in rows if r["family"] == f and f"{key}@{L}" in r]
        if v:
            out[f] = dict(median=float(np.median(v)), p95=float(np.quantile(v, 0.95)), n=len(v))
    return out


def classify(s):
    if s["swap"] > s["same_kind"]["p95"] and s["swap"] > s["out_kind"]["p95"]:
        return "specific"
    if s["same_kind"]["median"] > s["out_kind"]["p95"]:
        return "kind_selective"
    if all(s["out_kind"]["median"] > s[f]["p95"] for f in NONLENS):
        return "lens_general"
    return "indiscriminate"


def expected_for(c, k, cands, hop2, partners):
    return [(w, top_answer(c, cands, hop2.format(w))[0]) for w in partners]


# ---- stages -----------------------------------------------------------------------------------------

def stage_repro(c: Ctx):
    """Two of experiment 004's swaps reproduce their W0 Delta C (along d, at the saved onset - 1) within 1%."""
    p = ROOT / "004_content_and_answer" / "results" / c.model_name / "w0_swaps.csv"
    if not p.exists():
        log("repro: no experiment 004 results for", c.model_name)
        return
    ref = {(r["question"], r["partner"]): r for r in csv.DictReader(open(p)) if r["arm"] == "c"}
    out = []
    for k, w in ([("france", "Spain"), ("italy", "Japan")] if c.dev else [("york", "Ottawa"), ("colosseum", "France")]):
        q = c.Q[k]
        L = q["answer_onset"] - 1
        pr = Prompt(c, k, "repro", q["user"], c.cfg["clue"][k], range(q["bridge_onset"], q["answer_onset"]), q["cands"],
                    q["orig"], L, L)
        exp = ref[(k, w)]["expected"]
        rows, _ = readout_prompt(c, pr, [(w, exp)], q["bridge"][0], random.Random(0), torch.Generator().manual_seed(0),
                                 None, "repro", save_raw=False, with_controls=False, read_layers=[L])
        mine = rows[0][f"dC_d@{L}"]
        theirs = float(np.mean([float(ref[(k, w)][f"dC{o}"]) for o in c.cfg["readout_offsets"]]))
        out.append(dict(question=k, partner=w, dC=mine, dC_004=theirs, rel_diff=abs(mine - theirs) / abs(theirs)))
        log("repro", rnd(out[-1], 5))
    jdump(dict(swaps=out, passes=all(x["rel_diff"] <= 0.01 for x in out)), c.out / "repro.json")


def stage_v1(c: Ctx):
    cf = c.cfg
    out = c.j("v1.json") if (c.out / "v1.json").exists() else {}
    for qi, k in enumerate(c.qs):
        if k in out:
            continue
        t0 = time.time()
        q = c.Q[k]
        pr = c.main_prompt(k)
        rng = random.Random(cf["seed"] + 13 * qi)
        gen = torch.Generator().manual_seed(cf["seed"] + 13 * qi)
        onm = on_manifold_pairs(c, cf["n_per_family"], rng)
        parts = expected_for(c, k, q["cands"], q["hop2"], cf["partners"][k])
        rows, raw = readout_prompt(c, pr, parts, q["bridge"][0], rng, gen, onm, "V1")
        write_csv(c.out / f"v1_runs_{k}.csv", rows)
        torch.save(raw, c.out / f"raw_v1_{k}.pt")
        res = dict(layers=dict(L_read=pr.L_read, L_early=pr.L_early), partners=parts)
        for L, nm in ((pr.L_read, "L_read"), (pr.L_early, "L_early")):
            s = summarise(rows, L)
            s["class"] = classify(s)
            s["minus_source"] = summarise(rows, L, "minus_source")
            s["norm"] = summarise(rows, L, "norm")
            s["per_dose_swap"] = float(np.mean([r[f"per_dose@{L}"] for r in rows if r["family"] == "swap"]))
            res[nm] = s
        res["class"] = res["L_read"]["class"] if res["L_read"]["class"] == res["L_early"]["class"] else "unstable"
        res["profile"] = {f: {L: float(np.median([r[f"prof@{L}"] for r in rows if r["family"] == f])) for L in pr.profile}
                          for f in ["swap"] + FAMILIES}
        res["profile_p95"] = {f: {L: float(np.quantile([r[f"prof@{L}"] for r in rows if r["family"] == f], 0.95))
                                  for L in pr.profile} for f in FAMILIES}
        res["dose_by_layer"] = [r["dose_by_layer"] for r in rows if r["family"] == "swap"]
        res["control_dLD"] = {f: dict(median=float(np.median([r["dLD"] for r in rows if r["family"] == f])),
                                      max_abs=float(np.max(np.abs([r["dLD"] for r in rows if r["family"] == f]))))
                              for f in FAMILIES}
        res["swap_dLD"] = [r["dLD"] for r in rows if r["family"] == "swap"]
        res["natural"] = natural_matrix(c, k, pr)
        res["seconds"] = time.time() - t0
        out[k] = res
        jdump(out, c.out / "v1.json")
        log("V1", k, "class", res["class"], res["L_read"]["class"], res["L_early"]["class"], f"{res['seconds']:.0f}s")
    cnt = collections.Counter(v["class"] for k, v in out.items() if k in c.qs)
    out["_counts"] = dict(cnt)
    jdump(out, c.out / "v1.json")
    log("V1 counts", dict(cnt))


def natural_matrix(c, k, pr):
    """Rows: 003's kept natural prompts for k's tier-1 partners; columns: those partners' t_perp at L_read."""
    from wsb.hooks import capture_residuals
    from wsb.swap import Prompt as SP
    a = c.arch
    if c.dev:
        return None
    p5 = ROOT / "003_swap_tracing" / "results" / c.model_name / "s5.csv"
    c3 = yaml.safe_load(open(ROOT / "003_swap_tracing" / "config.yaml"))
    kept = [(r["partner"], r["expected"]) for r in csv.DictReader(open(p5)) if r["question"] == k and r["kept"] == "True"]
    if len(kept) < 2:
        return dict(n=len(kept))
    L = pr.L_read

    def C_of(text):
        P = SP(a, text)
        st = {}
        with torch.no_grad(), capture_residuals(a, [L], st, positions=[P.n + o for o in c.cfg["readout_offsets"]]):
            a.model(input_ids=torch.tensor([P.ids], device=a.device))
        return st[L][0].float()                                    # [3, d]
    h0 = C_of(pr.text)
    M = np.zeros((len(kept), len(kept)))
    for i, (wi, _) in enumerate(kept):
        hi = C_of(chat_text(c, c3["natural"][k][wi])) - h0
        for j, (wj, ej) in enumerate(kept):
            t = perp(lens_dir(c, wj, L)[None], answer_basis(c, pr, ej, L))[0]
            M[i, j] = float((hi @ t).mean())
    n = len(kept)
    stat = lambda m: float(np.mean(np.diag(m)) - (m.sum() - np.trace(m)) / (n * n - n))  # noqa: E731
    obs = stat(M)
    perms = list(itertools.permutations(range(n)))
    null = [stat(M[:, list(p)]) for p in perms]
    return dict(partners=[w for w, _ in kept], matrix=M.tolist(), stat=obs,
                p=float(np.mean([x >= obs for x in null])), n_perms=len(perms))


def lens_rank(c, h, tok, l):
    lg = c.arch.lens_logits(h[None], l)[0]
    return int((lg > lg[tok]).sum())


def clue_matrix(c, k, pr_main, bf):
    """Rows: clues (same template); columns: their bridges. Ranks at the clue's last token (window layers) and at
    the readout positions (main L_read and L_early)."""
    from wsb.bridges import probe_tokens
    from wsb.hooks import capture_residuals
    from wsb.swap import Prompt as SP
    a = c.arch
    m = c.words["matrix"][k]
    tmpl = c.cfg["bridge_free"]["matrix"][k].get("template", c.cfg["bridge_free"].get("template"))
    clues = [r[0] for r in m]
    bridges = [r[1] for r in m]
    btok = [probe_tokens(a.tok, b)[0] for b in bridges]
    layers = sorted(set(pr_main.window) | {pr_main.L_read, pr_main.L_early})
    at_clue = np.zeros((len(clues), len(bridges), len(pr_main.window)), dtype=int)
    at_read = {L: np.zeros((len(clues), len(bridges), 3), dtype=int) for L in (pr_main.L_read, pr_main.L_early)}
    for i, cl in enumerate(clues):
        text = chat_text(c, tmpl.format(cl) if i else bf["text"])
        P = SP(a, text)
        last = P.positions_of(cl if i else bf["clue"])[-1]
        st = {}
        with torch.no_grad(), capture_residuals(a, layers, st):
            a.model(input_ids=torch.tensor([P.ids], device=a.device))
        for li, l in enumerate(pr_main.window):
            for j, t in enumerate(btok):
                at_clue[i, j, li] = lens_rank(c, st[l][0, last].float(), t, l)
        for L in at_read:
            for pi, o in enumerate(c.cfg["readout_offsets"]):
                for j, t in enumerate(btok):
                    at_read[L][i, j, pi] = lens_rank(c, st[L][0, P.n + o].float(), t, L)
    best = int(np.argmin(at_clue[0, 0]))
    evoked = bool(all(at_clue[0, 0, best] < at_clue[i, 0, best] for i in range(1, len(clues))))
    present = {L: bool(any(all(at_read[L][0, 0, pi] < at_read[L][i, 0, pi] for i in range(1, len(clues))) for pi in range(3)))
               for L in at_read}
    return dict(clues=clues, bridges=bridges, best_layer=pr_main.window[best], at_clue_best=at_clue[:, :, best].tolist(),
                at_clue_bridge_by_layer=at_clue[:, 0, :].tolist(),
                at_read={str(L): v.tolist() for L, v in at_read.items()}, evoked=evoked,
                present=bool(all(present.values())), present_by_layer={str(L): v for L, v in present.items()})


def measured_layers(c, pr):
    """The prompt's own L_read (measured onset - 1) and L_early from the answer's lens rank at the last position."""
    from wsb.hooks import capture_residuals
    a = c.arch
    t = pr.first_tok(pr.orig)
    st = {}
    with torch.no_grad(), capture_residuals(a, list(range(a.n_layers)), st, positions=[pr.n - 1]):
        a.model(input_ids=torch.tensor([pr.P.ids], device=a.device))
    ranks = [lens_rank(c, st[l][0, 0].float(), t, l) for l in range(a.n_layers)]
    onset = next((l for l in range(a.n_layers) if all(r < 10 for r in ranks[l:])), a.n_layers)
    early = max([l for l in range(onset) if ranks[l] >= 1000], default=None)
    return dict(onset=onset, L_read=onset - 1, L_early=early, ranks=ranks)


def side_prompt(c, k, name, user, clue, cands, orig, pr_main):
    """A prompt read at the main question's layers (window, profile and rule layers of the main question)."""
    pr = Prompt(c, k, name, user, clue, pr_main.window, cands, orig, pr_main.L_read, pr_main.L_early)
    return pr


def stage_v2(c: Ctx):
    from wsb.bridges import answer_prob, drop, remove_words, with_edits
    cf = c.cfg
    v1 = c.j("v1.json")
    out = {}
    bfc = cf["bridge_free"]
    keys = [k for k in (["colosseum", "mozart", "york"] if not c.dev else c.qs) if k in c.qs]
    for qi, k in enumerate(keys):
        q = c.Q[k]
        pr_main = c.main_prompt(k)
        res = {}
        if k == "york":
            sc = bfc["york_screen"]
            text = chat_text(c, sc["text"])
            pa = candidate_probs(c, LETTERS, text).get("Y", 0.0)
            pos = list(range(len(c.arch.tok(text, add_special_tokens=False)["input_ids"])))
            dr = drop(pa, answer_prob(c.arch, text, ["Y"], with_edits(c.arch, remove_words(c.arch, q["bridge"], pr_main.window, pos))))
            res["york_screen"] = dict(P=pa, ablation_drop=dr, passes=pa >= 0.5 and dr < 0.1)
            bf = dict(text=sc["text"], clue=sc["clue"])
        else:
            bf = bfc[k]
        cands = LETTERS if not c.dev else {w: [w] for w in [" P", " T", " E", " C", " F", " I", " R"]}
        orig, porig = top_answer(c, cands, bf["text"])
        pr = side_prompt(c, k, "bridge_free", bf["text"], bf["clue"], cands, orig, pr_main)
        res.update(prompt=bf["text"], answer=orig, P=porig, own_layers=measured_layers(c, pr))
        res["matrix"] = clue_matrix(c, k, pr_main, bf)
        rng = random.Random(cf["seed"] + 101 + qi)
        gen = torch.Generator().manual_seed(cf["seed"] + 101 + qi)
        onm = on_manifold_pairs(c, cf["n_per_family"], rng)
        parts = [(w, orig) for w in cf["partners"][k]]
        rows, raw = readout_prompt(c, pr, parts, q["bridge"][0], rng, gen, onm, "V2")
        write_csv(c.out / f"v2_runs_{k}.csv", rows)
        torch.save(raw, c.out / f"raw_v2_{k}.pt")
        fw = {}
        for L, nm in ((pr_main.L_read, "L_read"), (pr_main.L_early, "L_early")):
            pd = float(np.mean([r[f"per_dose@{L}"] for r in rows if r["family"] == "swap"]))
            p95 = {f: float(np.quantile([r[f"per_dose@{L}"] for r in rows if r["family"] == f], 0.95)) for f in FAMILIES}
            main = v1[k][nm]["per_dose_swap"]
            fw[nm] = dict(per_dose=pd, main_per_dose=main, p95=p95,
                          forwarded=bool(pd >= 0.5 * main and all(pd > p95[f] for f in NONLENS)))
        res["forwarding"] = fw
        res["forwarded"] = all(v["forwarded"] for v in fw.values())
        ev, prs, fwd = res["matrix"]["evoked"], res["matrix"]["present"], res["forwarded"]
        res["label"] = ("not evoked (uninformative)" if not ev else "unasked broadcast" if prs and fwd
                        else "asked-only" if not prs and not fwd else f"evoked, present={prs}, forwarded={fwd}")
        res["in_overall"] = k != "york" or res["york_screen"]["passes"]
        out[k] = res
        jdump(out, c.out / "v2.json")
        log("V2", k, res["label"], rnd(dict(evoked=ev, present=prs, forwarded=fwd)))
    ev = [k for k, v in out.items() if v["in_overall"] and v["matrix"]["evoked"]]
    nb = sum(out[k]["label"] == "unasked broadcast" for k in ev)
    na = sum(out[k]["label"] == "asked-only" for k in ev)
    out["_overall"] = dict(evoked=ev, unasked_broadcast=nb, asked_only=na,
                           label="uninformative" if len(ev) < 2 else "B-like" if nb >= 2 else "L-like" if na >= 2 else "mixed")
    jdump(out, c.out / "v2.json")
    log("V2 overall", out["_overall"])


def stage_v3(c: Ctx):
    cf = c.cfg
    k = "york" if not c.dev else c.qs[0]
    q = c.Q[k]
    pr_main = c.main_prompt(k)
    v1, v2 = c.j("v1.json"), c.j("v2.json")
    d1 = [float(r["dose"]) for r in csv.DictReader(open(c.out / f"v1_runs_{k}.csv")) if r["family"] == "swap"]
    out = dict(letter=dict(profile=v1[k]["profile"], p95=v1[k]["profile_p95"], dose=float(np.mean(d1))))
    for qi, (name, spec) in enumerate(cf["york_questions"].items()):
        if not isinstance(spec, dict):
            continue
        cands = {w: [w] for w in spec["answers"]}
        orig, porig = top_answer(c, cands, spec["text"])
        pr = side_prompt(c, k, name, spec["text"], cf["clue"][k], cands, orig, pr_main)
        parts = expected_for(c, k, cands, spec["hop2"], cf["partners"][k])
        rng = random.Random(cf["seed"] + 201 + qi)
        gen = torch.Generator().manual_seed(cf["seed"] + 201 + qi)
        onm = on_manifold_pairs(c, cf["n_per_family"], rng)
        rows, raw = readout_prompt(c, pr, parts, q["bridge"][0], rng, gen, onm, "V3")
        write_csv(c.out / f"v3_runs_{name}.csv", rows)
        torch.save(raw, c.out / f"raw_v3_{name}.pt")
        dose = float(np.mean([r["dose"] for r in rows if r["family"] == "swap"]))
        out[name] = dict(answer=orig, P=porig, partners=parts, own_layers=measured_layers(c, pr), dose=dose,
                         profile={f: {L: float(np.median([r[f"prof@{L}"] for r in rows if r["family"] == f])) for L in pr.profile}
                                  for f in ["swap"] + FAMILIES},
                         p95={f: {L: float(np.quantile([r[f"prof@{L}"] for r in rows if r["family"] == f], 0.95)) for L in pr.profile}
                              for f in FAMILIES})
        jdump(out, c.out / "v3.json")
        log("V3", name, orig, round(porig, 3), parts)
    if k in v2:
        bf = v2[k]
        rows = list(csv.DictReader(open(c.out / f"v2_runs_{k}.csv")))
        prof = sorted({int(x.split("@")[1]) for x in rows[0] if x.startswith("prof@")})
        out["bridge_free"] = dict(answer=bf["answer"], dose=float(np.mean([float(r["dose"]) for r in rows if r["family"] == "swap"])),
                                  profile={f: {L: float(np.median([float(r[f"prof@{L}"]) for r in rows if r["family"] == f]))
                                               for L in prof} for f in ["swap"] + FAMILIES},
                                  p95={f: {L: float(np.quantile([float(r[f"prof@{L}"]) for r in rows if r["family"] == f], 0.95))
                                           for L in prof} for f in FAMILIES})
    jdump(out, c.out / "v3.json")


# ---- summary ----------------------------------------------------------------------------------------

def _f(x, n=2):
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return "–" if x is None else str(x)


def stage_summary(c: Ctx):
    o = c.out
    jd = lambda n: json.load(open(o / n)) if (o / n).exists() else None  # noqa: E731
    md = [f"# Experiment 005 on {c.model_name}: tables", "", "Generated by `run.py --stages summary`.", ""]
    rp = jd("repro.json")
    if rp:
        md += ["## Reproduction", "", "| question | partner | ΔC here | ΔC in 004 | relative difference |", "|---|---|---|---|---|"]
        md += [f"| {x['question']} | {x['partner']} | {_f(x['dC'], 4)} | {_f(x['dC_004'], 4)} | {x['rel_diff']:.2e} |" for x in rp["swaps"]]
        md += ["", f"Passes: {rp['passes']}", ""]
    v1 = jd("v1.json")
    if v1:
        md += ["## V1: swap vs dose-matched controls (value = mean <Δh, t⊥> over the readout positions)", "",
               "| question | layer | swap | same-kind med / p95 | out-of-kind med / p95 | random iso med / p95 | random lens med / p95 | on-manifold med / p95 | class |",
               "|---|---|---|---|---|---|---|---|---|"]
        for k, v in v1.items():
            if k.startswith("_"):
                continue
            for nm in ("L_read", "L_early"):
                s = v[nm]
                md.append(f"| {k} | {nm} {v['layers'][nm]} | {_f(s['swap'])} | " + " | ".join(
                    f"{_f(s[f]['median'])} / {_f(s[f]['p95'])}" for f in FAMILIES) + f" | {s['class']} |")
        md += ["", "Class per question (same at both layers, else unstable): " +
               ", ".join(f"{k}: {v['class']}" for k, v in v1.items() if not k.startswith("_")) +
               f". Counts: {v1.get('_counts')}", ""]
        md += ["| question | layer | −source part: swap / same-kind med | ‖Δh‖: swap / same-kind med / random iso med | swap ΔLD | controls' max \\|ΔLD\\| by family |",
               "|---|---|---|---|---|---|"]
        for k, v in v1.items():
            if k.startswith("_"):
                continue
            for nm in ("L_read", "L_early"):
                s = v[nm]
                md.append(f"| {k} | {nm} | {_f(s['minus_source']['swap'])} / {_f(s['minus_source']['same_kind']['median'])} | "
                          f"{_f(s['norm']['swap'])} / {_f(s['norm']['same_kind']['median'])} / {_f(s['norm']['random_iso']['median'])} | "
                          f"{' '.join(_f(x, 1) for x in v['swap_dLD'])} | " +
                          ", ".join(f"{f} {_f(v['control_dLD'][f]['max_abs'], 1)}" for f in FAMILIES) + " |")
        md += ["", "Profiles (medians; swap, then each family's p95 in brackets):", ""]
        for k, v in v1.items():
            if k.startswith("_"):
                continue
            Ls = list(v["profile"]["swap"])
            md += [f"**{k}**", "", "| layer | " + " | ".join(Ls) + " |", "|---|" + "---|" * len(Ls),
                   "| swap | " + " | ".join(_f(v["profile"]["swap"][L]) for L in Ls) + " |"]
            md += [f"| {f} p95 | " + " | ".join(_f(v["profile_p95"][f][L]) for L in Ls) + " |" for f in FAMILIES]
            nat = v.get("natural")
            if nat and nat.get("matrix"):
                md += ["", f"Natural matrix ({', '.join(nat['partners'])}; rows natural prompts, columns partner directions): " +
                       "; ".join(" ".join(_f(x) for x in row) for row in nat["matrix"]) +
                       f". Diagonal minus off-diagonal {_f(nat['stat'])}, permutation p = {_f(nat['p'], 3)} ({nat['n_perms']} permutations)."]
            md += ["", f"Dose by window layer (per swap): {' || '.join(v['dose_by_layer'])}", ""]
    v2 = jd("v2.json")
    if v2:
        md += ["## V2: bridge-free prompts", ""]
        for k, v in v2.items():
            if k.startswith("_"):
                continue
            m = v["matrix"]
            md += [f"**{k}**: {v['prompt']} (answer {v['answer']}, P {_f(v['P'])}); own onset {v['own_layers']['onset']}, "
                   f"L_early {v['own_layers']['L_early']}" + (f"; York screening {v['york_screen']}" if "york_screen" in v else ""), "",
                   f"Clue-by-bridge ranks at the clue's last token, layer {m['best_layer']} (rows clues {m['clues']}, columns bridges {m['bridges']}): "
                   + "; ".join(" ".join(str(x) for x in row) for row in m["at_clue_best"]) + f". Evoked: {m['evoked']}.", "",
                   "In the answer region (rows clues; the real bridge's rank at −8, −5, −1): " + "; ".join(
                       f"L{L}: " + " / ".join(" ".join(str(x) for x in row[0]) for row in arr) for L, arr in m["at_read"].items())
                   + f". Present: {m['present']} {m['present_by_layer']}.", ""]
            md += ["| layer | per-dose swap | main question per-dose | random iso p95 | random lens p95 | on-manifold p95 | same-kind p95 | out-of-kind p95 | forwarded |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for nm, f in v["forwarding"].items():
                md.append(f"| {nm} | {_f(f['per_dose'], 4)} | {_f(f['main_per_dose'], 4)} | " +
                          " | ".join(_f(f["p95"][x], 4) for x in ["random_iso", "random_lens", "on_manifold", "same_kind", "out_kind"]) +
                          f" | {f['forwarded']} |")
            md += ["", f"Label: **{v['label']}** (in the overall label: {v['in_overall']})", ""]
        md += [f"**Overall Q2:** {v2.get('_overall')}", ""]
    v3 = jd("v3.json")
    if v3:
        md += ["## V3: York, one swap, several questions (per-dose swap medians; non-lens p95 per dose in brackets)", ""]
        for name, v in v3.items():
            if "profile" not in v:
                continue
            d = v.get("dose") or 1.0
            Ls = list(v["profile"]["swap"])
            md += [f"**{name}** (answer {v.get('answer', 'Toronto letter')}, dose {_f(d, 3)})", "",
                   "| layer | " + " | ".join(Ls) + " |", "|---|" + "---|" * len(Ls),
                   "| swap / dose | " + " | ".join(_f(float(v["profile"]["swap"][L]) / d, 3) for L in Ls) + " |",
                   "| max non-lens p95 / dose | " + " | ".join(_f(max(float(v["p95"][f][L]) for f in NONLENS) / d, 3) for L in Ls) + " |", ""]
    (o / "tables.md").write_text("\n".join(md))
    log("wrote tables.md")


def main():
    import sys
    if "--reference-kernel" in sys.argv:              # block flash-linear-attention so transformers uses its torch path
        sys.modules["fla"] = None
        sys.argv.remove("--reference-kernel")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--stages", nargs="+", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    c = Ctx(args.model or cfg["model"])
    if args.only:
        c.qs = [q for q in c.qs if q in args.only]
    for s in args.stages:
        log("stage", s)
        t0 = time.time()
        globals()[f"stage_{s}"](c)
        if s == "words":
            c.words = c.j("words_resolved.json")
        log("stage", s, f"done in {time.time() - t0:.0f}s")
    log("DONE")


if __name__ == "__main__":
    main()
