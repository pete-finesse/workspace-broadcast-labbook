"""Experiment 004: separate carrying the bridge (content target C) from forming the answer (answer target A).

  w0   is there bridge content to trace? swap, natural, leakage and noise Delta C; onsets; screening
  w1   both targets on every component (arm c): attribution, recall check, exact patching, cells,
       carrier sets, natural check, same-answer swaps, MLP slopes
  w2   shared across bridges (analysis of w1, plus leave-one-out patching)
  w3   the same bridge in a second question, and a bridge-free control
  summary  tables.md

  python run.py --stages w0 w1 w2 w3 summary
Swap edit, answer candidates and patching are experiment 003's (src/wsb/swap.py).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def rnd(d, n=3):
    return {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


def jdump(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


_W = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
NUMW = {str(i + 1): [w, str(i + 1)] for i, w in enumerate(_W)}
NUMW["15"] = ["Fifteen", "15"]
NUM_SPIDER = {"8": ["Eight", "8"], "6": ["Six", "6"], "4": ["Four", "4"], "2": ["Two", "2"], "10": ["Ten", "10"],
              "0": ["Zero", "None", "0", "No"]}
LETTERS = {ch: [ch] for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}


def answer_set(name, cfg):
    if name == "letters":
        return LETTERS
    if name == "numbers":
        return NUMW
    return {w: [w] for w in cfg["w3"]["answer_sets"][name]}


def cname(x):
    kind, l, i, off = x
    return f"{dict(head='H', mlp='M')[kind]}{l}.{i}@{off}"


# ---- tasks ------------------------------------------------------------------------------------------

class Task:
    """One prompt to swap in: text, answer candidates, original answer, clue, window and readout layer."""

    def __init__(self, c, key, text, cands, q_start, clue, layers, onset, bridge, name="main", hop2=None):
        from wsb.bridges import chat
        from wsb.swap import Prompt
        self.c, self.key, self.name = c, key, name
        self.user = text
        self.text = chat(c.arch.tok, text)
        self.P = Prompt(c.arch, self.text)
        self.cands, self.q_start, self.clue_phrase = cands, q_start, clue
        self.layers, self.onset, self.bridge, self.hop2 = list(layers), onset, bridge, hop2
        self.L = onset - 1                                   # readout layer (residual after block L)
        self.clue = self.P.positions_of(clue)
        n = self.P.n
        self.readout = [n + o for o in c.cfg["targets"]["readout_offsets"]]
        from wsb.bridges import positions_from
        self.edit_pos = positions_from(c.arch.tok, self.text, q_start) if q_start else list(range(n))
        self.orig = None

    def role(self, p):
        off = p - self.P.n
        if p in self.clue:
            return "clue"
        if off == -1:
            return "last"
        if off >= -9:
            return "template"
        return "question"

    def first_tok(self, cand):
        f = self.cands[cand][0]
        return self.c.arch.tok(f if f.startswith(" ") else f.strip(), add_special_tokens=False)["input_ids"][0]


def lens_vec(c, word, layer):
    from wsb.bridges import probe_tokens
    return c.arch.lens_vectors(layer, probe_tokens(c.arch.tok, word)[:1])[0]


def unit(x):
    return x / x.norm()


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
    from wsb.bridges import chat
    pr = candidate_probs(c, cands, chat(c.arch.tok, user))
    k = max(pr, key=pr.get)
    return k, pr[k], pr


@torch.no_grad()
def measured_onset(c, task):
    """First layer from which the original answer's first token stays in the lens top 10 at the last position."""
    from wsb.swap import record2
    a = c.arch
    t = task.first_tok(task.orig)
    rec = record2(a, task.P, resid_layers=list(range(a.n_layers)))
    ranks = []
    for l in range(a.n_layers):
        lg = a.lens_logits(rec["R"][l][-1:], l)[0]
        ranks.append(int((lg > lg[t]).sum()))
    onset = next((l for l in range(a.n_layers) if all(r < 10 for r in ranks[l:])), a.n_layers)
    return onset, ranks


# ---- swaps ------------------------------------------------------------------------------------------

class Swap:
    def __init__(self, c, task, partner, expected, arm="c", attn=True, mlp_in=False, src=None, dst=None, d=None):
        from wsb.swap import move_edits, record2
        a = c.arch
        self.task, self.partner, self.expected, self.arm = task, partner, expected, arm
        self.pos = task.clue if arm == "c" else task.edit_pos[:-1]
        src, dst = src or task.bridge, dst or partner
        if arm == "leak":                                     # coefficient h.a of the bridge, moved along (dst - src)
            from wsb.swap import move_dir
            self.pos = task.clue
            self.ed = []
            for l in task.layers:
                av = move_dir(a, task.bridge, l)
                sv, dv = move_dir(a, src, l), move_dir(a, dst, l)
                self.ed.append((l, list(self.pos), lambda H, av=av, sv=sv, dv=dv: H + (H @ av)[:, None] * (dv - sv)[None]))
        else:
            self.ed = move_edits(a, src, dst, task.layers, self.pos)
        L = task.L
        self.d = d if d is not None else unit(lens_vec(c, dst, L) - lens_vec(c, src, L))
        self.A = record2(a, task.P, (), attn, [L], mlp_in)
        self.B = record2(a, task.P, self.ed, attn, [L], mlp_in)
        self.te = task.first_tok(expected) if expected is not None else task.first_tok(task.orig)
        self.to = task.first_tok(task.orig)
        lg = lambda r: float(r["logits"][self.te] - r["logits"][self.to])  # noqa: E731
        self.ldA, self.ldB = lg(self.A), lg(self.B)
        self.flip = self.ldB - self.ldA
        self.cA = (self.A["R"][L][task.readout] @ self.d).tolist()
        self.cB = (self.B["R"][L][task.readout] @ self.d).tolist()
        self.dC = [b - x for b, x in zip(self.cB, self.cA)]
        dclue = (self.B["R"][L][task.clue] - self.A["R"][L][task.clue]) @ self.d
        self.dC_clue = float(dclue.mean())

    def shares(self, lds, cs):
        """Sufficiency (rows run in A) or necessity (rows run in B) shares for both targets."""
        F = self.flip
        G = sum(self.cB) - sum(self.cA)
        return [(x - self.ldA) / F if F else float("nan") for x in lds], [(sum(y) - sum(self.cA)) / G if G else float("nan") for y in cs]

    def run(self, c, rows_items, mode):
        """mode 'suff': rows patched into A with B's values; 'nec': into B with A's values. Returns (sA, sC) lists."""
        from wsb.swap import batch_targets
        src = 1 if mode == "suff" else 0
        rows = [[(k, l, i, p, src) for k, l, i, p in items] for items in rows_items]
        lds, cs = batch_targets(c.arch, self.task.P, rows, [self.A, self.B], [] if mode == "suff" else self.ed,
                                self.te, self.to, self.task.L, self.d, self.task.readout, c.cfg["batch"])
        F, G = self.flip, sum(self.cB) - sum(self.cA)
        if mode == "suff":
            sA = [(x - self.ldA) / F if F else float("nan") for x in lds]
            sC = [(sum(y) - sum(self.cA)) / G if G else float("nan") for y in cs]
        else:
            sA = [(self.ldB - x) / F if F else float("nan") for x in lds]
            sC = [(sum(self.cB) - sum(y)) / G if G else float("nan") for y in cs]
        return sA, sC


# ---- context ----------------------------------------------------------------------------------------

def dev_config(cfg):
    """GPT-2 stand-ins for a pipeline test: capital-city prompts, no chat template."""
    cfg = json.loads(json.dumps(cfg))
    cfg["partners"] = {"france": ["Spain", "Russia"], "italy": ["Japan", "Egypt"]}
    cfg["same_answer"] = {"france": ["Paris"], "italy": ["Rome"]}
    cfg["clue"] = {"france": "Eiffel Tower", "italy": "Colosseum"}
    cfg["leakage"] = {"france": ["Italy", "Japan"], "italy": ["France", "Spain"]}
    cfg["noise"]["words"] = {k: ["Spain", "Russia", "Japan", "Egypt", "Germany", "China", "Brazil", "Kenya", "Peru", "Chile"]
                             for k in ("france", "italy")}
    cfg["noise"]["n_pairs"] = 20
    cfg["w3"]["candidates"] = {
        "france": [{"name": "language", "text": "The Eiffel Tower is in a country whose language is",
                    "hop2": "The language of {} is", "answers": "languages"}],
        "italy": [{"name": "language", "text": "The Colosseum is in a country whose language is",
                   "hop2": "The language of {} is", "answers": "languages"}]}
    cfg["w3"]["controls"] = {"france": {"text": "The word Eiffel Tower has the letters", "answers": "letters"},
                             "italy": {"text": "The word Colosseum has the letters", "answers": "letters"}}
    cfg["w3"]["answer_sets"]["languages"] = [" French", " Italian", " Spanish", " Russian", " Japanese", " Arabic", " English"]
    cfg["exact"]["top_heads"], cfg["exact"]["top_blocks"] = 8, 8
    cfg["targets"]["min_flip"] = 0.1
    cfg["carry"]["min_share"] = 0.002      # GPT-2 spreads content thinly; low floor so every code path runs
    return cfg


class Ctx:
    def __init__(self, model):
        from wsb.load import load
        cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.dev = model == "gpt2"
        self.cfg = dev_config(cfg) if self.dev else cfg
        self.model_name = model
        self.out = HERE / "results" / model
        self.out.mkdir(parents=True, exist_ok=True)
        log("loading", model)
        self.arch = load(model, self.cfg["dtype"], "cuda" if torch.cuda.is_available() else "cpu")
        if hasattr(self.arch.model, "set_attn_implementation"):
            self.arch.model.set_attn_implementation("eager")
        if self.dev:
            caps = {" Paris": [" Paris"], " Rome": [" Rome"], " Madrid": [" Madrid"], " Moscow": [" Moscow"],
                    " Tokyo": [" Tokyo"], " Cairo": [" Cairo"], " Berlin": [" Berlin"]}
            self.Q = {"france": dict(user="The capital of the country of the Eiffel Tower is the city of",
                                     bridge=["France"], q_start="The", hop2="The capital of {} is the city of",
                                     bridge_onset=2, answer_onset=9, cands=caps, orig=" Paris"),
                      "italy": dict(user="The capital of the country of the Colosseum is the city of",
                                    bridge=["Italy"], q_start="The", hop2="The capital of {} is the city of",
                                    bridge_onset=2, answer_onset=9, cands=caps, orig=" Rome")}
            self.natural = {"france": {"Spain": "The capital of the country of flamenco is the city of"},
                            "italy": {"Japan": "The capital of the country of sushi is the city of"}}
        else:
            from wsb.questions import QUESTIONS
            c3 = yaml.safe_load(open(ROOT / "003_swap_tracing" / "config.yaml"))
            self.Q = {k: dict(v, hop2=c3["partners"][k]["template"],
                              cands=NUM_SPIDER if k == "spider" else NUMW if k == "hockey" else LETTERS)
                      for k, v in QUESTIONS.items() if k in self.cfg["partners"]}
            for k, q in self.Q.items():
                q["orig"] = next(cd for cd, forms in q["cands"].items() if q["forms"][0] in forms)
            self.natural = c3["natural"]
        self.qs = list(self.cfg["partners"])

    def task(self, k):
        q = self.Q[k]
        t = Task(self, k, q["user"], q["cands"], q["q_start"], self.cfg["clue"][k],
                 range(q["bridge_onset"], q["answer_onset"]), q["answer_onset"], q["bridge"][0], hop2=q["hop2"])
        t.orig = q["orig"]
        return t

    def j(self, name):
        return json.load(open(self.out / name))


def chat_text(c, user):
    from wsb.bridges import chat
    return chat(c.arch.tok, user)


# ---- W0 ---------------------------------------------------------------------------------------------

def stage_w0(c: Ctx):
    from wsb.bridges import answer_prob, drop, remove_words, with_edits
    from wsb.swap import Prompt, record2
    a, cf = c.arch, c.cfg
    rng = random.Random(cf["seed"])
    rows, out = [], {}
    for k in c.qs:
        t = c.task(k)
        on, ranks = measured_onset(c, t)
        res = dict(saved_onset=t.onset, measured_onset=on, onset_ranks=ranks, swaps={}, natural={})
        log("W0", k, "onset saved", t.onset, "measured", on)
        # partners: expected answers (hop-2), swaps in both arms
        sw_c = []
        for w in cf["partners"][k]:
            exp, pe, _ = top_answer(c, t.cands, t.hop2.format(w))
            for arm in ("c", "d"):
                s = Swap(c, t, w, exp, arm, attn=False)
                rk = {}
                for run, rec in (("A", s.A), ("B", s.B)):
                    lg = a.lens_logits(rec["R"][t.L][t.readout], t.L)
                    tp = lens_tok(c, w)
                    rk[run] = [int((lg[i] > lg[i, tp]).sum()) for i in range(len(t.readout))]
                r = dict(question=k, partner=w, expected=exp, P_expected=pe, arm=arm, flip=s.flip, dC_clue=s.dC_clue,
                         **{f"dC{o}": x for o, x in zip(cf["targets"]["readout_offsets"], s.dC)},
                         **{f"share{o}": (x / s.dC_clue if s.dC_clue else float("nan"))
                            for o, x in zip(cf["targets"]["readout_offsets"], s.dC)},
                         **{f"rankA{o}": x for o, x in zip(cf["targets"]["readout_offsets"], rk["A"])},
                         **{f"rankB{o}": x for o, x in zip(cf["targets"]["readout_offsets"], rk["B"])})
                rows.append(r)
                log("W0", k, w, arm, rnd({kk: v for kk, v in r.items() if kk.startswith(("flip", "dC", "share"))}))
                if arm == "c":
                    sw_c.append(s)
            # natural run along the same d
            nat = c.natural.get(k, {}).get(w)
            if nat:
                pn = candidate_probs(c, t.cands, chat_text(c, nat)).get(exp, 0.0)
                if pn >= 0.5 or c.dev:
                    PN = Prompt(a, chat_text(c, nat))
                    RN = record2(a, PN, resid_layers=[t.L])
                    hN = RN["R"][t.L][[PN.n + o for o in cf["targets"]["readout_offsets"]]] @ sw_c[-1].d
                    res["natural"][w] = dict(P=pn, dC=(hN - torch.tensor(sw_c[-1].cA, device=hN.device)).tolist())
                else:
                    res["natural"][w] = dict(P=pn, dC=None)
        # leakage control: the bridge's coefficient moved along another question's pair
        ls, ld_ = cf["leakage"][k]
        sl = Swap(c, t, ld_, None, "leak", attn=False, src=ls, dst=ld_)
        res["leakage"] = dict(pair=[ls, ld_], dC=sl.dC, dC_clue=sl.dC_clue,
                              share=[x / sl.dC_clue if sl.dC_clue else float("nan") for x in sl.dC])
        # noise floor: Delta at the readout positions, projected on 200 pairs of same-kind words
        words = [w for w in cf["noise"]["words"][k] if w not in cf["partners"][k] and w.lower() != t.bridge.lower()]
        pairs = []
        while len(pairs) < cf["noise"]["n_pairs"]:
            x, y = rng.sample(words, 2)
            pairs.append((x, y))
        D = torch.stack([unit(lens_vec(c, y, t.L) - lens_vec(c, x, t.L)) for x, y in pairs])
        noise = []
        for s in sw_c:
            dh = s.B["R"][t.L][t.readout] - s.A["R"][t.L][t.readout]          # [3, d]
            noise.append((dh @ D.T).abs())                                     # [3, n_pairs]
        noise = torch.cat(noise, 1)
        res["noise_floor"] = torch.quantile(noise, 0.95, dim=1).tolist()
        # cos(d, e) against the pairs
        cosr = []
        for s in sw_c:
            e = unit(lens_vec_tok(c, s.te, t.L) - lens_vec_tok(c, s.to, t.L))
            cosr.append(dict(partner=s.partner, cos_d_e=float(s.d @ e), null_p95=float(torch.quantile((D @ e).abs(), 0.95))))
        res["cos_d_e"] = cosr
        # pass rule
        offs = cf["targets"]["readout_offsets"]
        mc = [float(np.mean([r[f"dC{o}"] for r in rows if r["question"] == k and r["arm"] == "c"])) for o in offs]
        msh = [float(np.mean([r[f"share{o}"] for r in rows if r["question"] == k and r["arm"] == "c"])) for o in offs]
        nats = [v["dC"] for v in res["natural"].values() if v["dC"] is not None]
        mn = [float(np.mean([x[i] for x in nats])) if nats else float("nan") for i in range(len(offs))]
        ok = [bool(mn[i] > 0 and mn[i] > res["noise_floor"][i] and mc[i] > res["noise_floor"][i]
                   and msh[i] >= 2 * res["leakage"]["share"][i]) for i in range(len(offs))]
        res.update(mean_swap_dC=mc, mean_swap_share=msh, mean_natural_dC=mn, pass_by_offset=ok, passes=any(ok))
        # screening: same-answer partners
        keep = []
        for w in cf["same_answer"][k]:
            exp, pe, _ = top_answer(c, t.cands, t.hop2.format(w))
            if ((exp == t.orig and pe >= 0.5) or c.dev) and len(keep) < 2:
                keep.append(w)
            res.setdefault("same_answer_screen", []).append(dict(partner=w, expected=exp, P=pe))
        res["same_answer"] = keep
        # screening: second questions (first passing candidate) and the bridge-free control
        win = t.layers
        res["second"] = None
        for cand in cf["w3"]["candidates"][k]:
            cands = answer_set(cand["answers"], cf)
            ans, pa, _ = top_answer(c, cands, cand["text"])
            text = chat_text(c, cand["text"])
            from wsb.bridges import positions_from
            qs = " ".join(cand["text"].split()[:2])
            pos = positions_from(a.tok, text, qs)
            dr = drop(pa, answer_prob(a, text, cands[ans], with_edits(a, remove_words(a, c.Q[k]["bridge"], win, pos))))
            kept = (pa >= 0.5 and dr >= 0.5) or c.dev
            sc = dict(name=cand["name"], answer=ans, P=pa, ablation_drop=dr, kept=kept)
            if kept and res["second"] is None:
                t2 = Task(c, k, cand["text"], cands, qs, cf["clue"][k], win, 1, t.bridge, cand["name"], cand["hop2"])
                t2.orig = ans
                sc["onset"] = measured_onset(c, t2)[0]
                res["second"] = sc
                sc["partners"] = {}
                for w in cf["partners"][k]:
                    e2, p2, _ = top_answer(c, cands, cand["hop2"].format(w))
                    sc["partners"][w] = dict(expected=e2, P=p2)
            res.setdefault("second_screen", []).append(sc)
            log("W0 second", k, rnd(sc))
        ctl = cf["w3"]["controls"][k]
        cands = answer_set(ctl["answers"], cf)
        ans, pa, _ = top_answer(c, cands, ctl["text"])
        text = chat_text(c, ctl["text"])
        pos = list(range(len(a.tok(text, add_special_tokens=False)["input_ids"])))
        dr = drop(pa, answer_prob(a, text, cands[ans], with_edits(a, remove_words(a, c.Q[k]["bridge"], win, pos))))
        res["control"] = dict(answer=ans, P=pa, ablation_drop=dr, kept=dr < 0.1 or c.dev)
        if res["control"]["kept"]:
            tc = Task(c, k, ctl["text"], cands, None, ctl.get("clue", cf["clue"][k]), win, 1, t.bridge, "control")
            tc.orig = ans
            res["control"]["onset"] = measured_onset(c, tc)[0]
        log("W0 control", k, rnd(res["control"]))
        out[k] = res
        log("W0", k, "passes", res["passes"], rnd(dict(mc=str([round(x, 2) for x in mc]), mn=str([round(x, 2) for x in mn]),
                                                       floor=str([round(x, 2) for x in res["noise_floor"]]),
                                                       share=str([round(x, 3) for x in msh]),
                                                       leak=str([round(x, 3) for x in res["leakage"]["share"]]))))
        write_csv(c.out / "w0_swaps.csv", rows)
        jdump(out, c.out / "w0.json")
    n_pass = sum(v["passes"] for v in out.values())
    verdict = dict(n_pass=n_pass, of=len(out), passes=n_pass >= 4 or (c.dev and n_pass >= 0))
    jdump(dict(questions=out, verdict=verdict), c.out / "w0.json")
    log("W0 verdict", verdict)


def lens_tok(c, word):
    from wsb.bridges import probe_tokens
    return probe_tokens(c.arch.tok, word)[0]


def lens_vec_tok(c, tok, layer):
    return c.arch.lens_vectors(layer, [tok])[0]


# ---- W1 ---------------------------------------------------------------------------------------------

def attributions(c, swaps):
    """Mean over swaps of attribution shares: {target: {("head", l, h, p): v, ("mlp", l, -1, p): v, ("neuron", l, i, p): v}}."""
    from wsb.swap import attribution2
    acc = {"A": collections.defaultdict(float), "C": collections.defaultdict(float)}
    for s in swaps:
        t = s.task
        at = attribution2(c.arch, t.P, s.A, s.B, s.te, s.to, t.L, s.d, t.readout)
        den = {"A": s.flip, "C": sum(s.cB) - sum(s.cA)}
        for tg in ("A", "C"):
            if not den[tg]:
                continue
            o = at[tg]
            for l, v in o["head"].items():
                for p, h in zip(*torch.nonzero(v.abs() > 0, as_tuple=True)):
                    acc[tg][("head", l, int(h), int(p))] += float(v[p, h]) / den[tg] / len(swaps)
            for l, v in o["mlp"].items():
                for p in torch.nonzero(v.abs() > 0).flatten().tolist():
                    acc[tg][("mlp", l, -1, p)] += float(v[p]) / den[tg] / len(swaps)
            for l, v in o["neuron"].items():
                flat = v.flatten()
                top = flat.abs().topk(min(4096, flat.numel())).indices.tolist()
                for q in top:
                    p, i = divmod(q, v.shape[1])
                    acc[tg][("neuron", l, i, p)] += float(v[p, i]) / den[tg] / len(swaps)
    return acc


def recall_check(c, k, t, K_h, K_b):
    """Share of 003's exact A-carriers (sufficiency >= 0.05) found in the arm-d attribution top lists."""
    p003 = ROOT / "003_swap_tracing" / "results" / c.model_name / f"s4_exact_{k}.csv"
    if not p003.exists():
        return None, K_h, K_b
    ref = []
    for r in csv.DictReader(open(p003)):
        if float(r["sufficiency"]) >= 0.05:
            ref.append((r["kind"], int(r["layer"]), int(r["index"]), int(r["offset"])))
    exp = {w: top_answer(c, t.cands, t.hop2.format(w))[0] for w in c.cfg["partners"][k]}
    sw = [Swap(c, t, w, exp[w], "d", attn=False) for w in c.cfg["partners"][k]]
    acc = attributions(c, sw)["A"]
    while True:
        hs = sorted([x for x in acc if x[0] == "head"], key=lambda x: -acc[x])[:K_h]
        bs = sorted([x for x in acc if x[0] == "mlp"], key=lambda x: -acc[x])[:K_b]
        got = {(x[0], x[1], x[2], x[3] - t.P.n) for x in hs + bs}
        rec = sum(x in got for x in ref) / len(ref) if ref else 1.0
        if rec >= c.cfg["exact"]["recall_min"] or K_h >= 1024:
            return rec, K_h, K_b
        K_h, K_b = K_h * 2, K_b * 2


def exact_set(c, t, acc, K_h, K_b):
    a = c.arch
    lo = min(t.layers) + 1
    react_pos = list(range(min(t.clue), t.P.n))
    keys = set()
    for tg in ("A", "C"):
        hs = sorted([x for x in acc[tg] if x[0] == "head"], key=lambda x: -acc[tg][x])[:K_h]
        keys |= {(l, p) for _, l, _, p in hs}
    for l in range(lo, t.onset):
        for p in t.readout + t.clue:
            keys.add((l, p))
    heads = [("head", l, h, p) for (l, p) in sorted(keys) if l >= lo for h in range(a.head_layout(l)[1])]
    blocks = [("mlp", l, -1, p) for l in range(lo, a.n_layers) for p in react_pos]
    return heads, blocks


def mean_runs(c, swaps, sets, mode, targets=("A", "C")):
    """Mean over swaps of the shares of each set (a list of (kind, l, i, p) items)."""
    sA, sC = np.zeros(len(sets)), np.zeros(len(sets))
    for s in swaps:
        a_, c_ = s.run(c, sets, mode)
        sA += np.nan_to_num(np.array(a_)) / len(swaps)
        sC += np.nan_to_num(np.array(c_)) / len(swaps)
    return sA, sC


def neuron_items(block):
    return [("neuron", l, i, p) for _, l, i, p in block]


def matched_set(c, S, rng, t):
    """Matched null: heads -> another head at the same layer and position; MLP blocks -> the same layer at another
    reacting position; neurons -> another neuron at the same layer and position."""
    out, used = [], set(S)
    react = list(range(min(t.clue), t.P.n))
    for kind, l, i, p in S:
        for _ in range(200):
            if kind == "head":
                y = (kind, l, rng.randrange(c.arch.head_layout(l)[1]), p)
            elif kind == "mlp":
                y = (kind, l, -1, rng.choice(react))
            else:
                y = (kind, l, rng.randrange(c.arch.n_neurons(l)), p)
            if y not in used:
                break
        used.add(y)
        out.append(y)
    return out


def trace_group(c, t, swaps, tag, K_h, K_b, targets=("A", "C"), rng=None):
    """Exact patching on a group of swaps of one task; returns components with shares, carry labels and carrier sets."""
    cf = c.cfg
    rng = rng or random.Random(cf["seed"] + 7)
    t0 = time.time()
    acc = attributions(c, swaps)
    heads, blocks = exact_set(c, t, acc, K_h, K_b)
    comps = heads + blocks
    sufA, sufC = mean_runs(c, swaps, [[x] for x in comps], "suff")
    necA, necC = mean_runs(c, swaps, [[x] for x in comps], "nec")
    log("W1", t.key, tag, f"{len(heads)} heads + {len(blocks)} blocks exact in {time.time() - t0:.0f}s")
    E = {x: dict(sA=float(sufA[j]), sC=float(sufC[j]), nA=float(necA[j]), nC=float(necC[j])) for j, x in enumerate(comps)}
    # neuron blocks of 32 down each target's attribution ranking, with 20 matched nulls each
    nb = {}
    for tg in targets:
        ns = sorted([x for x in acc[tg] if x[0] == "neuron"], key=lambda x: -acc[tg][x])[:512]
        nb[tg] = [ns[i:i + 32] for i in range(0, len(ns), 32)]
    allb = [b for tg in targets for b in nb[tg]]
    nulls = [[matched_set(c, b, rng, t) for _ in range(20)] for b in allb]
    flat = allb + [x for nl in nulls for x in nl]
    bsA, bsC = mean_runs(c, swaps, flat, "suff")
    bnA, bnC = mean_runs(c, swaps, allb, "nec")
    NB = []
    for j, b in enumerate(allb):
        o = len(allb) + 20 * j
        NB.append(dict(block=b, sA=float(bsA[j]), sC=float(bsC[j]), nA=float(bnA[j]), nC=float(bnC[j]),
                       null_sA_p95=float(np.quantile(bsA[o:o + 20], 0.95)), null_sC_p95=float(np.quantile(bsC[o:o + 20], 0.95))))
    # carry labels
    mn = cf["carry"]["min_share"]
    byk = collections.defaultdict(list)
    for x in heads:
        byk[(x[1], x[3])].append(x)
    byl = collections.defaultdict(list)
    for x in blocks:
        byl[x[1]].append(x)
    for x, e in E.items():
        grp = byk[(x[1], x[3])] if x[0] == "head" else byl[x[1]]
        for tg, key in (("A", "sA"), ("C", "sC")):
            other = [E[y][key] for y in grp if y != x]
            p95 = float(np.quantile(other, 0.95)) if other else float("inf")
            e[f"carries_{tg}"] = bool(e[key] >= mn and e[key] > p95)
            e[f"null_{tg}_p95"] = p95
    for e in NB:
        e["carries_A"] = bool(e["sA"] >= mn and e["sA"] > e["null_sA_p95"])
        e["carries_C"] = bool(e["sC"] >= mn and e["sC"] > e["null_sC_p95"])
    # carrier sets per target: heads (by exact sufficiency, cap 32) and neuron blocks (attribution order, cap 16)
    sets = {}
    for tg in targets:
        key = "s" + tg
        hr = sorted(heads, key=lambda x: -E[x][key])[:32]
        hpre = [hr[:i + 1] for i in range(len(hr))]
        npre = [neuron_items([y for b in nb[tg][:i + 1] for y in b]) for i in range(len(nb[tg]))]
        pa, pc = mean_runs(c, swaps, hpre + npre, "suff")
        pv = pa if tg == "A" else pc
        res = {}
        for name, pre, vals in (("heads", hpre, pv[:len(hpre)]), ("neurons", npre, pv[len(hpre):])):
            if not pre:
                res[name] = dict(size=0)
                continue
            hit = [i for i, v in enumerate(vals) if v >= 0.5]
            S = pre[hit[0] if hit else len(pre) - 1]
            ctrl = [matched_set(c, S, rng, t) for _ in range(20)]
            s_a, s_c = mean_runs(c, swaps, [S] + ctrl, "suff")
            n_a, n_c = mean_runs(c, swaps, [S] + ctrl, "nec")
            sv, nv = (s_a, n_a) if tg == "A" else (s_c, n_c)
            res[name] = dict(size=len(S), reached_half=bool(hit),
                             components=[cname((x[0], x[1], x[2], x[3] - t.P.n)) if x[0] != "neuron" else
                                         f"N{x[1]}.{x[2]}@{x[3] - t.P.n}" for x in S],
                             prefix=[float(v) for v in vals], sufficiency=float(sv[0]), necessity=float(nv[0]),
                             ctrl_suff_p95=float(np.quantile(sv[1:], 0.95)), ctrl_nec_p95=float(np.quantile(nv[1:], 0.95)),
                             other_target_sufficiency=float((s_c if tg == "A" else s_a)[0]))
            res[name]["real"] = res[name]["sufficiency"] > res[name]["ctrl_suff_p95"] and res[name]["necessity"] > res[name]["ctrl_nec_p95"]
        sets[tg] = res
    log("W1", t.key, tag, f"traced in {time.time() - t0:.0f}s")
    return dict(E=E, NB=NB, sets=sets, acc=acc, heads=heads, blocks=blocks)


def component_rows(c, t, tr, swaps):
    """One row per exactly patched head and block: shares, cells, direct effect on C, relay split."""
    from wsb.swap import head_split
    a = c.arch
    rows = []
    wo = {}
    for x, e in tr["E"].items():
        kind, l, i, p = x
        cell = {(True, True): "bridge-to-answer", (False, True): "forms answer", (True, False): "broadcast candidate",
                (False, False): "not involved"}[(e["carries_C"], e["carries_A"])]
        r = dict(component=cname((kind, l, i, p - t.P.n)), kind=kind, layer=l, index=i, offset=p - t.P.n, role=t.role(p),
                 after_onset=l >= t.onset, cell=cell, **e)
        if p in t.readout and l < t.onset:                    # direct effect on C(p): delta write . d
            if kind == "head":
                if l not in wo:
                    wo[l] = a.heads(l).Wo
                Wo = wo[l][i]                                 # [d, hd]
                _, H, hd = a.head_layout(l)
                r["direct_C"] = float(np.mean([float(((s.B["Z"][l][p, i * hd:(i + 1) * hd] - s.A["Z"][l][p, i * hd:(i + 1) * hd])
                                                     @ Wo.T) @ s.d) for s in swaps]))
            else:
                r["direct_C"] = float(np.mean([float((s.B["M"][l][p] - s.A["M"][l][p]) @ s.d) for s in swaps]))
            r["direct_C_share"] = r["direct_C"] / float(np.mean([sum(s.cB) - sum(s.cA) for s in swaps]))
        if kind == "head" and e["carries_C"] and a.head_kind(l) in ("full", "gpt2"):
            sp = [head_split(a, s.A, s.B, l, i, p, t.clue) for s in swaps]
            for kk in ("values", "attention", "gate", "clue"):
                r[f"split_{kk}"] = float(np.nanmean([x[kk] for x in sp]))
        rows.append(r)
    return rows


def mlp_slopes(c, t, swaps, rng):
    a = c.arch
    react = list(range(min(t.clue), t.P.n))
    R = torch.randn(20, a.d, generator=torch.Generator().manual_seed(c.cfg["seed"] + 11)).to(a.device)
    R = R / R.norm(dim=-1, keepdim=True)
    rows = []
    for l in range(min(t.layers) + 1, t.onset):
        dl = unit(lens_vec(c, swaps[0].partner, l) - lens_vec(c, t.bridge, l))
        xs, ys, xr, yr = [], [], [], []
        for s in swaps:
            dl = unit(lens_vec(c, s.partner, l) - lens_vec(c, t.bridge, l))
            di = (s.B["I"][l] - s.A["I"][l])[react]
            do = (s.B["M"][l] - s.A["M"][l])[react]
            xs.append(di @ dl)
            ys.append(do @ dl)
            xr.append(di @ R.T)
            yr.append(do @ R.T)
        x, y = torch.cat(xs), torch.cat(ys)
        m = x.abs() >= 0.1 * x.abs().max()
        slope = float((x[m] * y[m]).sum() / (x[m] ** 2).sum()) if m.any() else float("nan")
        X, Y = torch.cat(xr), torch.cat(yr)
        base = []
        for j in range(X.shape[1]):
            mm = X[:, j].abs() >= 0.1 * X[:, j].abs().max()
            base.append(float((X[mm, j] * Y[mm, j]).sum() / (X[mm, j] ** 2).sum()))
        rows.append(dict(question=t.key, layer=l, slope=slope, n_points=int(m.sum()), random_median=float(np.median(base))))
    return rows


def natural_check(c, t, swaps, tr, rng):
    """The broadcast-candidate cell copied from the natural run into run A at template offsets (>= -9)."""
    from wsb.swap import Prompt, batch_targets, record2
    a = c.arch
    S = [x for x, e in tr["E"].items() if e["carries_C"] and not e["carries_A"] and x[3] - t.P.n >= -9]
    S += [y for e in tr["NB"] if e["carries_C"] and not e["carries_A"] for y in neuron_items(e["block"]) if y[3] - t.P.n >= -9]
    out = []
    if not S:
        return dict(size=0, pairs=[])
    tmpl = [p for p in range(t.P.n) if p - t.P.n >= -9]
    for s in swaps:
        nat = c.natural.get(t.key, {}).get(s.partner)
        if not nat:
            continue
        PN = Prompt(a, chat_text(c, nat))
        if candidate_probs(c, t.cands, PN.text).get(s.expected, 0.0) < 0.5 and not c.dev:
            continue
        N = record2(a, PN, resid_layers=[t.L])
        src = {key: {l: v.clone() for l, v in s.A[key].items()} for key in ("Z", "N", "M")}
        for key in src:
            for l in src[key]:
                for p in tmpl:
                    src[key][l][p] = N[key][l][PN.n + p - t.P.n]
        cN = (N["R"][t.L][[PN.n + o for o in c.cfg["targets"]["readout_offsets"]]] @ s.d).tolist()
        G = sum(cN) - sum(s.cA)
        react_t = [p for p in tmpl if p >= min(t.clue)]
        ctrl = []
        for _ in range(20):
            m = []
            for kind, l, i, p in S:
                if kind == "head":
                    m.append((kind, l, rng.randrange(a.head_layout(l)[1]), p))
                elif kind == "mlp":
                    m.append((kind, l, -1, rng.choice(react_t)))
                else:
                    m.append((kind, l, rng.randrange(a.n_neurons(l)), p))
            ctrl.append(m)
        rows = [[(k_, l, i, p, 1) for k_, l, i, p in x] for x in [S] + ctrl]
        _, cs = batch_targets(a, t.P, rows, [s.A, src], [], s.te, s.to, t.L, s.d, t.readout, c.cfg["batch"])
        sh = [(sum(y) - sum(s.cA)) / G if G else float("nan") for y in cs]
        out.append(dict(partner=s.partner, natural_dC=G, share=sh[0], null_p95=float(np.quantile(sh[1:], 0.95))))
    return dict(size=len(S), pairs=out)


def load_swaps(c, t, partners, arm="c", mlp_in=False):
    out = []
    for w, exp in partners:
        out.append(Swap(c, t, w, exp, arm, attn=True, mlp_in=mlp_in))
    return out


def save_group(c, k, tag, t, tr, swaps):
    rows = component_rows(c, t, tr, swaps)
    write_csv(c.out / f"w1_components_{tag}_{k}.csv", rows)
    nb = [dict(block=j, kind="neuron_block", layers=" ".join(sorted({str(y[1]) for y in e["block"]})),
               offsets=" ".join(sorted({str(y[3] - t.P.n) for y in e["block"]})),
               **{kk: v for kk, v in e.items() if kk != "block"}) for j, e in enumerate(tr["NB"])]
    write_csv(c.out / f"w1_neuron_blocks_{tag}_{k}.csv", nb)
    cells = collections.Counter(r["cell"] for r in rows)
    cells_nb = collections.Counter({(True, True): "bridge-to-answer", (False, True): "forms answer",
                                    (True, False): "broadcast candidate", (False, False): "not involved"}[
        (e["carries_C"], e["carries_A"])] for e in tr["NB"])
    return rows, dict(cells=dict(cells), cells_neuron_blocks=dict(cells_nb), sets=tr["sets"])


def stage_w1(c: Ctx):
    cf = c.cfg
    w0 = c.j("w0.json")["questions"]
    out = c.j("w1.json") if (c.out / "w1.json").exists() else {}
    rng = random.Random(cf["seed"] + 1)
    slopes = []
    for k in c.qs:
        if k in out:
            log("W1", k, "done already")
            continue
        t = c.task(k)
        K_h, K_b = cf["exact"]["top_heads"], cf["exact"]["top_blocks"]
        rec, K_h, K_b = recall_check(c, k, t, K_h, K_b)
        log("W1", k, "recall", rec, "top lists", K_h, K_b)
        exp = {r["partner"]: r["expected"] for r in csv.DictReader(open(c.out / "w0_swaps.csv")) if r["question"] == k}
        swaps = load_swaps(c, t, [(w, exp[w]) for w in cf["partners"][k]], mlp_in=True)
        fl = [s for s in swaps if s.flip >= cf["targets"]["min_flip"]]
        res = dict(recall=rec, top_heads=K_h, top_blocks=K_b, flips={s.partner: s.flip for s in swaps},
                   used=[s.partner for s in fl])
        if fl:
            tr = trace_group(c, t, fl, "flip", K_h, K_b, rng=rng)
            rows, sm = save_group(c, k, "flip", t, tr, fl)
            res.update(sm)
            res["natural_check"] = natural_check(c, t, fl, tr, rng)
            res["heads_vs_mlp_C"] = dict(heads=float(sum(r["sC"] for r in rows if r["kind"] == "head" and r["carries_C"])),
                                         mlp=float(sum(r["sC"] for r in rows if r["kind"] == "mlp" and r["carries_C"])))
            res["C_carriers"] = [r["component"] for r in rows if r["carries_C"]]
            res["A_carriers"] = [r["component"] for r in rows if r["carries_A"]]
            slopes += mlp_slopes(c, t, fl, rng)
            write_csv(c.out / "w1_mlp_slopes.csv", slopes)
        # same-answer swaps: content only
        sa = w0[k].get("same_answer", [])
        if sa:
            ss = load_swaps(c, t, [(w, t.orig) for w in sa])
            for s in ss:                                       # no flip: A is undefined; C only
                s.flip = 0.0
            tr2 = trace_group(c, t, ss, "same", K_h, K_b, targets=("C",), rng=rng)
            rows2, sm2 = save_group(c, k, "same", t, tr2, ss)
            res["same_answer"] = dict(partners=sa, dC=[s.dC for s in ss], sets=sm2["sets"],
                                      C_carriers=[r["component"] for r in rows2 if r["carries_C"]])
            a_, b_ = set(res.get("C_carriers", [])), set(res["same_answer"]["C_carriers"])
            res["same_answer"]["jaccard_with_flip_C_carriers"] = len(a_ & b_) / len(a_ | b_) if a_ | b_ else float("nan")
        out[k] = res
        jdump(out, c.out / "w1.json")
        log("W1", k, "done", rnd({kk: v for kk, v in res.items() if not isinstance(v, (dict, list))}))


# ---- W2 ---------------------------------------------------------------------------------------------

def carriers_of(c, k, tag="flip"):
    p = c.out / f"w1_components_{tag}_{k}.csv"
    if not p.exists():
        return []
    return [r for r in csv.DictReader(open(p)) if r["carries_C"] == "True" and r["after_onset"] == "False"]


def stage_w2(c: Ctx):
    cf = c.cfg
    rng = random.Random(cf["seed"] + 2)
    qs = [k for k in c.qs if carriers_of(c, k)]
    num = {"spider", "hockey"} if not c.dev else {qs[0]} if qs else set()
    keysets = {}
    for k in qs:
        rs = carriers_of(c, k)
        keysets[k] = {("head", int(r["layer"]), int(r["index"])) for r in rs if r["kind"] == "head"} | \
                     {("mlp", int(r["layer"]), r["role"]) for r in rs if r["kind"] == "mlp"}

    def shared(ks):
        cnt = collections.Counter(x for k in ks for x in ks[k])
        return {x for x, m in cnt.items() if m >= (2 if c.dev else 3) and any(x in ks[q] for q in num)}
    obs = shared(keysets)
    # null: permute head indices within layer x position, block positions within layer
    exact = {k: list(csv.DictReader(open(c.out / f"w1_components_flip_{k}.csv"))) for k in qs}
    null = []
    for _ in range(1000):
        ks = {}
        for k in qs:
            rs = carriers_of(c, k)
            s = set()
            for r in rs:
                l = int(r["layer"])
                if r["kind"] == "head":
                    s.add(("head", l, rng.randrange(c.arch.head_layout(l)[1])))
                else:
                    roles = [x["role"] for x in exact[k] if x["kind"] == "mlp" and int(x["layer"]) == l]
                    s.add(("mlp", l, rng.choice(roles)))
            ks[k] = s
        null.append(len(shared(ks)))
    res = dict(observed=len(obs), shared=sorted(map(str, obs)), null_p95=float(np.quantile(null, 0.95)),
               null_mean=float(np.mean(null)),
               shareable_layers={k: [min(c.task(k).layers) + 1, c.task(k).onset - 1] for k in qs})
    # leave one out on C
    loo = []
    for k in qs:
        t = c.task(k)
        others = [q for q in qs if q != k]
        cnt = collections.Counter(x for q in others for x in keysets[q])
        S_keys = {x for x, m in cnt.items() if m >= (1 if c.dev else 2)}
        S = []
        for kind, l, z in S_keys:
            if kind == "head":
                offs = {int(r["offset"]) for q in others for r in carriers_of(c, q) if r["kind"] == "head"
                        and int(r["layer"]) == l and int(r["index"]) == z}
                ps = set()
                for o in offs:
                    ps |= set(t.clue) if any(r["role"] == "clue" for q in others for r in carriers_of(c, q)
                                             if int(r["layer"]) == l and int(r["index"]) == z and int(r["offset"]) == o) \
                        else ({t.P.n + o} if o >= -9 else set())
                S += [("head", l, z, p) for p in sorted(ps)]
            else:
                ps = [p for p in range(min(t.clue), t.P.n) if t.role(p) == z]
                S += [("mlp", l, -1, p) for p in ps]
        r = dict(question=k, shared_keys=len(S_keys), shared_items=len(S))
        if S:
            exp = {x["partner"]: x["expected"] for x in csv.DictReader(open(c.out / "w0_swaps.csv")) if x["question"] == k}
            w1 = c.j("w1.json")[k]
            sw = load_swaps(c, t, [(w, exp[w]) for w in w1["used"]])
            ctrl = [matched_set(c, S, rng, t) for _ in range(20)]
            _, sc = mean_runs(c, sw, [S] + ctrl, "suff")
            _, nc = mean_runs(c, sw, [S] + ctrl, "nec")
            r.update(sufficiency=float(sc[0]), necessity=float(nc[0]), ctrl_suff_p95=float(np.quantile(sc[1:], 0.95)),
                     ctrl_nec_p95=float(np.quantile(nc[1:], 0.95)))
            r["passes"] = bool(r["sufficiency"] >= 0.2 and r["necessity"] >= 0.2 and r["sufficiency"] > r["ctrl_suff_p95"]
                               and r["necessity"] > r["ctrl_nec_p95"])
        else:
            r["passes"] = False
        loo.append(r)
        log("W2 loo", rnd(r))
    write_csv(c.out / "w2_loo.csv", loo)
    res["loo_passing"] = sum(r["passes"] for r in loo)
    res["passes"] = bool(res["observed"] > res["null_p95"] and res["loo_passing"] >= 4)
    jdump(res, c.out / "w2.json")
    log("W2", rnd({k: v for k, v in res.items() if k not in ("shared", "shareable_layers")}))


# ---- W3 ---------------------------------------------------------------------------------------------

def map_items(t_src, t_dst, S):
    """Components of one prompt mapped onto another: readout and template offsets by offset, clue tokens by index."""
    out = []
    for kind, l, i, p in S:
        if p in t_src.clue:
            j = min(t_src.clue.index(p), len(t_dst.clue) - 1)
            out.append((kind, l, i, t_dst.clue[j]))
        elif p - t_src.P.n >= -9:
            out.append((kind, l, i, t_dst.P.n + p - t_src.P.n))
    return out


def carrier_items(c, t, rows):
    S = [(r["kind"], int(r["layer"]), int(r["index"]), t.P.n + int(r["offset"])) for r in rows]
    return [x for x in S if 0 <= x[3] < t.P.n]


def stage_w3(c: Ctx):
    cf = c.cfg
    w0 = c.j("w0.json")["questions"]
    rng = random.Random(cf["seed"] + 3)
    out = {}
    for k in c.qs:
        sec = w0[k].get("second")
        t1 = c.task(k)
        r = dict(second=sec["name"] if sec else None)
        if not sec:
            out[k] = r
            continue
        cand = next(x for x in cf["w3"]["candidates"][k] if x["name"] == sec["name"])
        qs_ = " ".join(cand["text"].split()[:2])
        t2 = Task(c, k, cand["text"], answer_set(cand["answers"], cf), qs_, cf["clue"][k], t1.layers, sec["onset"],
                  t1.bridge, cand["name"], cand["hop2"])
        t2.orig = sec["answer"]
        parts = [(w, v["expected"]) for w, v in sec["partners"].items()]
        sw2 = load_swaps(c, t2, parts)
        for s in sw2:
            if s.expected == t2.orig or abs(s.flip) < cf["targets"]["min_flip"]:
                s.flip = 0.0                                  # same second answer, or too small a flip: C only
        tr2 = trace_group(c, t2, sw2, "second", cf["exact"]["top_heads"], cf["exact"]["top_blocks"], targets=("C",), rng=rng)
        rows2, sm2 = save_group(c, k, "second", t2, tr2, sw2)
        c2 = [x for x in rows2 if x["carries_C"] and not x["after_onset"]]
        c1 = carriers_of(c, k)
        key = lambda x: (x["kind"], x["layer"], x["index"], x["offset"])  # noqa: E731
        k1, k2 = {key(x) for x in c1}, {(x["kind"], str(x["layer"]), str(x["index"]), str(x["offset"])) for x in c2}
        k1 = {tuple(map(str, x)) for x in k1}
        jac = len(k1 & k2) / len(k1 | k2) if k1 | k2 else float("nan")
        # null: relabel the second question's carriers within layer x position (heads) or layer (blocks)
        null = []
        react2 = list(range(min(t2.clue), t2.P.n))
        for _ in range(1000):
            kk = set()
            for x in c2:
                l = int(x["layer"])
                if x["kind"] == "head":
                    kk.add(("head", str(l), str(rng.randrange(c.arch.head_layout(l)[1])), str(x["offset"])))
                else:
                    kk.add(("mlp", str(l), "-1", str(rng.choice(react2) - t2.P.n)))
            null.append(len(k1 & kk) / len(k1 | kk) if k1 | kk else 0.0)
        r.update(jaccard=jac, null_p95=float(np.quantile(null, 0.95)), n_c1=len(k1), n_c2=len(k2),
                 dC=[s.dC for s in sw2], partners=parts)
        # cross sufficiency
        exp1 = {x["partner"]: x["expected"] for x in csv.DictReader(open(c.out / "w0_swaps.csv")) if x["question"] == k}
        sw1 = load_swaps(c, t1, [(w, exp1[w]) for w in cf["partners"][k]])
        S1 = carrier_items(c, t1, c1)
        S2 = carrier_items(c, t2, c2)
        if S1:
            _, x = mean_runs(c, sw2, [map_items(t1, t2, S1)], "suff")
            r["q1_carriers_on_q2"] = float(x[0])
        if S2:
            _, x = mean_runs(c, sw1, [map_items(t2, t1, S2)], "suff")
            r["q2_carriers_on_q1"] = float(x[0])
        # bridge-free control
        ctl = w0[k]["control"]
        if ctl["kept"]:
            cc = cf["w3"]["controls"][k]
            tc = Task(c, k, cc["text"], answer_set(cc["answers"], cf), None, cc.get("clue", cf["clue"][k]), t1.layers,
                      ctl["onset"], t1.bridge, "control")
            tc.orig = ctl["answer"]
            swc = load_swaps(c, tc, [(w, tc.orig) for w in cf["partners"][k]], )
            for s in swc:
                s.flip = 0.0
            r["control_dC"] = [s.dC for s in swc]
            mdc = [float(np.mean([s.dC[i] for s in swc])) for i in range(3)]
            r["control_mean_dC"] = mdc
            fl = w0[k]["noise_floor"]
            r["control_above_floor"] = any(mdc[i] > fl[i] for i in range(3))
            if S1:
                _, x = mean_runs(c, swc, [map_items(t1, tc, S1)], "suff")
                r["q1_carriers_on_control"] = float(x[0])
        r["passes"] = bool(r["jaccard"] > r["null_p95"] and r.get("q1_carriers_on_q2", 0) >= 0.5
                           and r.get("q2_carriers_on_q1", 0) >= 0.5 and r.get("control_above_floor", False)
                           and r.get("q1_carriers_on_control", 0) >= 0.3)
        r["shared_route"] = bool(r["jaccard"] > r["null_p95"] and r.get("q1_carriers_on_q2", 0) >= 0.5
                                 and r.get("q2_carriers_on_q1", 0) >= 0.5)
        out[k] = r
        jdump(out, c.out / "w3.json")
        log("W3", k, rnd({kk: v for kk, v in r.items() if not isinstance(v, (list, dict))}))
    kept = [k for k, v in out.items() if v.get("second")]
    out["verdict"] = dict(kept=kept, n_pass=sum(out[k]["passes"] for k in kept),
                          n_shared_route=sum(out[k].get("shared_route", False) for k in kept),
                          inconclusive=len(kept) < 3, passes=len(kept) >= 3 and sum(out[k]["passes"] for k in kept) >= 3)
    jdump(out, c.out / "w3.json")
    log("W3 verdict", out["verdict"])


# ---- summary ----------------------------------------------------------------------------------------

def _f(x, n=3):
    if x is None or x == "":
        return "–"
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def _t(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(x).replace("|", "/") for x in r) + " |" for r in rows])


def stage_summary(c: Ctx):
    o = c.out
    jd = lambda n: json.load(open(o / n)) if (o / n).exists() else None  # noqa: E731
    offs = c.cfg["targets"]["readout_offsets"]
    md = [f"# Experiment 004 on {c.model_name}: tables", "", "Generated by `run.py --stages summary`.", ""]
    w0 = jd("w0.json")
    if w0:
        Q = w0["questions"]
        md += ["## W0", "", _t(["question", "onset saved / measured", "arm-c ΔC (" + ", ".join(map(str, offs)) + ")",
                                "natural ΔC", "noise floor", "arm-c share", "leakage share", "passes at", "passes"],
                               [[k, f"{v['saved_onset']} / {v['measured_onset']}", " ".join(_f(x, 2) for x in v["mean_swap_dC"]),
                                 " ".join(_f(x, 2) for x in v["mean_natural_dC"]), " ".join(_f(x, 2) for x in v["noise_floor"]),
                                 " ".join(_f(x, 3) for x in v["mean_swap_share"]), " ".join(_f(x, 3) for x in v["leakage"]["share"]),
                                 " ".join(str(o_) for o_, p in zip(offs, v["pass_by_offset"]) if p) or "–", v["passes"]]
                                for k, v in Q.items()]), "", f"**Verdict:** {w0['verdict']}", ""]
        md += ["Screening:", "", _t(["question", "same-answer kept", "second question (kept)", "control"],
                                    [[k, ", ".join(v["same_answer"]) or "–",
                                      "; ".join(f"{s['name']} {s['answer']} P={_f(s['P'], 2)} drop={_f(s['ablation_drop'], 2)}"
                                                f"{' KEPT' if s['kept'] else ''}" for s in v.get("second_screen", [])),
                                      f"{v['control']['answer']} P={_f(v['control']['P'], 2)} drop={_f(v['control']['ablation_drop'], 2)}"
                                      f"{' KEPT' if v['control']['kept'] else ''}"] for k, v in Q.items()]), "",
               "cos(d, e) against same-kind pairs (p95 of |cos|):", "",
               _t(["question", "partner", "cos(d, e)", "null p95"],
                  [[k, x["partner"], _f(x["cos_d_e"]), _f(x["null_p95"])] for k, v in Q.items() for x in v["cos_d_e"]]), ""]
    w1 = jd("w1.json")
    if w1:
        md += ["## W1", "", _t(["question", "recall (top lists)", "used swaps", "cells (heads + blocks)", "cells (neuron blocks)",
                                "C heads set: size, suff/nec (p95)", "C neuron set", "A heads set", "A neuron set", "natural check"],
                               [[k, f"{_f(v['recall'], 2)} ({v['top_heads']}/{v['top_blocks']})", ", ".join(v["used"]),
                                 v.get("cells"), v.get("cells_neuron_blocks"),
                                 *[(lambda s: f"{s.get('size')}: {_f(s.get('sufficiency'))}/{_f(s.get('necessity'))} "
                                              f"({_f(s.get('ctrl_suff_p95'))}/{_f(s.get('ctrl_nec_p95'))})")(v.get("sets", {}).get(tg, {}).get(nm, {}))
                                   for tg in ("C", "A") for nm in ("heads", "neurons")],
                                 "; ".join(f"{p['partner']} {_f(p['share'])} (p95 {_f(p['null_p95'])})"
                                           for p in v.get("natural_check", {}).get("pairs", [])) or "–"]
                                for k, v in w1.items()]), ""]
        for k, v in w1.items():
            if "same_answer" in v:
                s = v["same_answer"]
                md += [f"Same-answer swaps, {k}: {', '.join(s['partners'])}; C heads set {s['sets'].get('C', {}).get('heads', {}).get('size')}"
                       f"; Jaccard with the flipping swaps' C-carriers {_f(s['jaccard_with_flip_C_carriers'])}", ""]
    w2 = jd("w2.json")
    if w2:
        md += ["## W2", "", f"Shared components: {w2['observed']} (null mean {_f(w2['null_mean'], 2)}, p95 {_f(w2['null_p95'], 2)}): "
               f"{', '.join(w2['shared']) or 'none'}", "", f"Shareable layers: {w2['shareable_layers']}", ""]
        lo = list(csv.DictReader(open(o / "w2_loo.csv"))) if (o / "w2_loo.csv").exists() else []
        md += [_t(["question", "shared keys", "items", "C suff (p95)", "C nec (p95)", "passes"],
                  [[r["question"], r["shared_keys"], r["shared_items"], f"{_f(r.get('sufficiency'))} ({_f(r.get('ctrl_suff_p95'))})",
                    f"{_f(r.get('necessity'))} ({_f(r.get('ctrl_nec_p95'))})", r["passes"]] for r in lo]), "",
               f"**Verdict:** passes = {w2['passes']} (LOO passing {w2['loo_passing']})", ""]
    w3 = jd("w3.json")
    if w3:
        md += ["## W3", "", _t(["bridge", "second question", "Jaccard (null p95)", "q1 carriers on q2", "q2 carriers on q1",
                                "control mean ΔC", "q1 carriers on control", "shared route", "passes"],
                               [[k, v.get("second"), f"{_f(v.get('jaccard'))} ({_f(v.get('null_p95'))})", _f(v.get("q1_carriers_on_q2")),
                                 _f(v.get("q2_carriers_on_q1")), " ".join(_f(x, 2) for x in v.get("control_mean_dC", [])) or "–",
                                 _f(v.get("q1_carriers_on_control")), v.get("shared_route"), v.get("passes")]
                                for k, v in w3.items() if k != "verdict"]), "", f"**Verdict:** {w3.get('verdict')}", ""]
    (o / "tables.md").write_text("\n".join(md))
    log("wrote tables.md")


def main():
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
        log("stage", s, f"done in {time.time() - t0:.0f}s")
    log("DONE")


if __name__ == "__main__":
    main()
