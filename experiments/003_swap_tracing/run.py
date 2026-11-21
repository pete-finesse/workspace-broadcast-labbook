"""Experiment 003: swap the bridge's lens component onto a partner and trace which components carry the flip.

  s0   partners: expected answers, keep rule, distance          results/<model>/partners.csv, partners.json
  s1   where to swap (four position sets, window mode)           results/<model>/s1.csv, s1.json
  s2   one layer at a time                                        results/<model>/s2.csv, s2.json
  s4   what reacts (S3) and what carries it (S4), window mode     results/<model>/s3_*.csv, s4_*.csv, carriers.json
  s5   natural check                                              results/<model>/s5*.csv
  s6   shared across bridges                                      results/<model>/s6.csv, s6.json
  s7   tiers 2 and 3                                              results/<model>/s7.csv, s7.json

  python run.py --stages s0 s1 s2 s4 s5 s6 s7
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


def key_str(k):
    kind, l, i, off = k
    return f"{dict(head='H', neuron='N', mlp='M')[kind]}{l}.{i}@{off}"


def key_parse(s):
    kind = dict(H="head", N="neuron", M="mlp")[s[0]]
    li, off = s[1:].split("@")
    l, i = li.split(".")
    return (kind, int(l), int(i), int(off))


NUM_SPIDER = {"8": ["Eight", "8"], "6": ["Six", "6"], "4": ["Four", "4"], "2": ["Two", "2"], "10": ["Ten", "10"],
              "0": ["Zero", "None", "0", "No"]}
_W = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
NUMW = {str(i + 1): [w, str(i + 1)] for i, w in enumerate(_W)}
NUMW["15"] = ["Fifteen", "15"]
LETTERS = {c: [c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}


def dev_setup():
    """GPT-2 development stand-ins (pipeline test only)."""
    def q(key, user, bridge, ans):
        return key, dict(key=key, role="positive", user=user, bridge=[bridge], forms=[ans], answer_dirs=[ans],
                         q_start="The", hop2=f"The capital city of {bridge} is the city of", same_kind=[], noise=[],
                         bridge_onset=2, answer_onset=8)
    Q = dict(q(c.lower(), f"The capital city of the country of {c} is the city of", c, a)
             for c, a in [("France", " Paris"), ("Japan", " Tokyo"), ("Italy", " Rome"), ("Germany", " Berlin")])
    caps = {" Paris": [" Paris"], " Tokyo": [" Tokyo"], " Rome": [" Rome"], " Berlin": [" Berlin"],
            " Madrid": [" Madrid"], " London": [" London"], " Moscow": [" Moscow"], " Cairo": [" Cairo"]}
    part = {k: dict(template="The capital city of {} is the city of",
                    tier1=[x for x in ["Spain", "England", "Russia", "Egypt", "France", "Japan"] if x.lower() != k][:4],
                    tier2=["Madrid"], tier3=["table"]) for k in Q}
    clue = {k: Q[k]["bridge"][0] for k in Q}
    nat = {k: {"Spain": "The capital city of the country of flamenco and paella is the city of"} for k in Q}
    return Q, {k: caps for k in Q}, part, clue, nat


class Ctx:
    def __init__(self, model):
        from wsb.load import load
        self.cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.model_name = model
        self.out = HERE / "results" / model
        self.out.mkdir(parents=True, exist_ok=True)
        log("loading", model)
        self.arch = load(model, self.cfg["dtype"])
        m = self.arch.model
        if hasattr(m, "set_attn_implementation"):
            m.set_attn_implementation("eager")
        if model == "gpt2":
            self.Q, self.cands, self.partners, self.clue, self.natural = dev_setup()
        else:
            from wsb.questions import QUESTIONS
            self.Q = {k: v for k, v in QUESTIONS.items() if v["role"] == "positive"}
            self.partners = self.cfg["partners"]
            self.clue = self.cfg["clue"]
            self.natural = self.cfg["natural"]
            self.cands = {k: (NUM_SPIDER if k == "spider" else NUMW if k == "hockey" else LETTERS) for k in self.Q}
        self.qs = list(self.Q)
        self.dev = model == "gpt2"          # pipeline test: no keep threshold, every swap traced

    def text(self, k, user=None):
        from wsb.bridges import chat
        return chat(self.arch.tok, user if user is not None else self.Q[k]["user"])

    def window(self, k):
        q = self.Q[k]
        return list(range(q["bridge_onset"], q["answer_onset"]))

    def l_star(self, k):
        w = self.window(k)
        return (w[0] + w[-1]) // 2

    def orig_key(self, k):
        f = self.Q[k]["forms"][0]
        return next(c for c, forms in self.cands[k].items() if f in forms)

    def first_tok(self, k, cand):
        return self.arch.tok(self.cands[k][cand][0].strip() if not self.cands[k][cand][0].startswith(" ")
                             else self.cands[k][cand][0], add_special_tokens=False)["input_ids"][0]

    def kept(self, tier="tier1"):
        j = json.load(open(self.out / "partners.json"))
        return {k: j[k][tier] for k in self.qs}

    def j(self, name):
        return json.load(open(self.out / name))


@torch.no_grad()
def candidate_probs(c: Ctx, k, text, edits=()):
    """P(candidate) summed over its forms x formats ("{}", "**{}"), one batched pass."""
    from wsb.bridges import FORMATS, encode
    from wsb.hooks import residual_edits
    a = c.arch
    prompt = encode(a.tok, text)
    n = len(prompt)
    rows, owner = [], []
    for cand, forms in c.cands[k].items():
        for f in forms:
            for fmt in FORMATS:
                s = encode(a.tok, fmt.format(f.strip()) if not f.startswith(" ") else f)
                rows.append(s)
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


# ---- S0 -------------------------------------------------------------------------------------------

def stage_s0(c: Ctx):
    from wsb.bridges import probe_tokens
    a = c.arch
    rows, kept = [], {}
    for k in c.qs:
        L = c.l_star(k)
        vb = a.lens_vectors(L, probe_tokens(a.tok, c.Q[k]["bridge"][0])[:1])[0]
        orig = c.orig_key(k)
        pc = candidate_probs(c, k, c.text(k))
        top = max(pc, key=pc.get)
        kept[k] = {"original": orig, "original_top1": top, "P_original": pc[orig]}
        for tier in ("tier1", "tier2", "tier3"):
            kept[k][tier] = []
            for w in c.partners[k][tier]:
                pr = candidate_probs(c, k, c.text(k, c.partners[k]["template"].format(w)))
                exp = max(pr, key=pr.get)
                vp = a.lens_vectors(L, probe_tokens(a.tok, w)[:1])[0]
                piece = a.tok.decode(probe_tokens(a.tok, w)[:1])
                keep = exp != orig and (pr[exp] >= 0.5 or c.dev)
                r = dict(question=k, tier=tier, partner=w, piece=piece, expected=exp, P_expected=pr[exp],
                         P_original_on_hop2=pr.get(orig, 0.0), distance_cos=float(vp @ vb), kept=keep)
                rows.append(r)
                if keep:
                    kept[k][tier].append(dict(partner=w, expected=exp, distance=float(vp @ vb)))
                log("S0", rnd(r))
    write_csv(c.out / "partners.csv", rows)
    json.dump(kept, open(c.out / "partners.json", "w"), indent=1)


# ---- swaps -----------------------------------------------------------------------------------------

def position_sets(c: Ctx, k, text):
    from wsb.bridges import positions_from
    from wsb.swap import Prompt
    P = Prompt(c.arch, text)
    allp = positions_from(c.arch.tok, text, c.Q[k]["q_start"])
    return P, dict(a=allp, b=[P.n - 1], c=P.positions_of(c.clue[k]), d=allp[:-1])


def swap_once(c: Ctx, k, partner, expected, text, positions, layers, with_cands=True):
    from wsb.swap import Prompt, move_edits
    a = c.arch
    P = Prompt(a, text)
    ed = move_edits(a, c.Q[k]["bridge"][0], partner, layers, positions)
    te, to = c.first_tok(k, expected), c.first_tok(k, c.orig_key(k))
    with torch.no_grad():
        from wsb.hooks import residual_edits
        ids = torch.tensor([P.ids], device=a.device)
        lA = a.model(input_ids=ids).logits[0, -1].float()
        with residual_edits(a, ed):
            lB = a.model(input_ids=ids).logits[0, -1].float()
    ldA, ldB = float(lA[te] - lA[to]), float(lB[te] - lB[to])
    r = dict(LD_A=ldA, LD_B=ldB, flip=ldB - ldA)
    if with_cands:
        pc = candidate_probs(c, k, text, ed)
        top = max(pc, key=pc.get)
        r.update(top1_B=top, P_expected_B=pc.get(expected, 0.0), flips=top == expected)
    return r


def stage_s1(c: Ctx):
    kept = c.kept("tier1")
    rows = []
    for k in c.qs:
        text = c.text(k)
        P, sets = position_sets(c, k, text)
        for name, pos in sets.items():
            for pt in kept[k]:
                r = swap_once(c, k, pt["partner"], pt["expected"], text, pos, c.window(k))
                rows.append(dict(question=k, set=name, positions=f"{pos[0]}-{pos[-1]}" if pos else "", n_pos=len(pos),
                                 partner=pt["partner"], expected=pt["expected"], **r))
                log("S1", k, name, pt["partner"], rnd(r))
    write_csv(c.out / "s1.csv", rows)
    rate = {s: float(np.mean([r["flips"] for r in rows if r["set"] == s])) for s in "abcd"}
    mean = {s: float(np.mean([r["flip"] for r in rows if r["set"] == s])) for s in "abcd"}
    choice = next((s for s in "cbda" if rate[s] >= 0.8 * rate["a"]), "a")
    per_q = {k: {s: float(np.mean([r["flips"] for r in rows if r["set"] == s and r["question"] == k] or [0]))
                 for s in "abcd"} for k in c.qs}
    usable = [k for k in c.qs if (per_q[k][choice] >= 0.5 or c.dev) and kept[k]]
    j = dict(flip_rate=rate, mean_flip=mean, choice=choice, per_question_flip_rate=per_q, usable=usable)
    json.dump(j, open(c.out / "s1.json", "w"), indent=1)
    log("S1 choice", choice, "rates", rnd(rate), "usable", usable)


def chosen_positions(c: Ctx, k, text):
    P, sets = position_sets(c, k, text)
    return P, sets[c.j("s1.json")["choice"]]


def stage_s2(c: Ctx):
    kept = c.kept("tier1")
    rows, out = [], {}
    for k in c.qs:
        text = c.text(k)
        P, pos = chosen_positions(c, k, text)
        for l in c.window(k):
            for pt in kept[k]:
                r = swap_once(c, k, pt["partner"], pt["expected"], text, pos, [l])
                rows.append(dict(question=k, layer=l, partner=pt["partner"], **r))
        by = {l: [r for r in rows if r["question"] == k and r["layer"] == l] for l in c.window(k)}
        mean = {l: float(np.mean([r["flip"] for r in v])) for l, v in by.items() if v}
        rate = {l: float(np.mean([r["flips"] for r in v])) for l, v in by.items() if v}
        best = max(mean, key=mean.get) if mean else None
        out[k] = dict(mean_flip=mean, flip_rate=rate, best_layer=best,
                      single_layer=bool(rate) and max(rate.values()) >= 0.5)
        log("S2", k, "best layer", best, "max rate", max(rate.values()) if rate else None)
    write_csv(c.out / "s2.csv", rows)
    json.dump(out, open(c.out / "s2.json", "w"), indent=1)


# ---- S3 / S4 ----------------------------------------------------------------------------------------

def reacting(c: Ctx, layers, pos, n):
    lo = min(layers) + 1
    return [l for l in range(lo, c.arch.n_layers)], list(range(min(pos), n))


def trace_swap(c: Ctx, k, pt, text, pos, layers):
    """Records A and B, the reaction map, exact head and MLP-block patching, neuron attribution."""
    from wsb.swap import Prompt, batch_ld, move_edits, neuron_attribution, record
    a, cf = c.arch, c.cfg["s4"]
    P = Prompt(a, text)
    ed = move_edits(a, c.Q[k]["bridge"][0], pt["partner"], layers, pos)
    te, to = c.first_tok(k, pt["expected"]), c.first_tok(k, c.orig_key(k))
    A = record(a, P, attn=True)
    B = record(a, P, ed, attn=True)
    ldA = float(A["logits"][te] - A["logits"][to])
    ldB = float(B["logits"][te] - B["logits"][to])
    F = ldB - ldA
    Ls, Ps = reacting(c, layers, pos, P.n)
    react = []
    for l in Ls:
        _, H, hd = a.head_layout(l)
        dz = (B["Z"][l] - A["Z"][l]).reshape(P.n, H, hd).norm(dim=-1)            # [T, H]
        wn = a.mlp(l).Wd.norm(dim=0)                                              # [n]
        dn = (B["N"][l] - A["N"][l]).abs() * wn[None]                             # [T, n]
        for p in Ps:
            react.append(dict(layer=l, position=p, offset=p - P.n, kind=a.head_kind(l),
                              heads=float(dz[p].sum()), neurons=float(dn[p].sum()),
                              mlp=float((B["M"][l][p] - A["M"][l][p]).norm())))
    heads = [("head", l, h, p) for l in Ls for h in range(a.head_layout(l)[1]) for p in Ps]
    mlps = [("mlp", l, -1, p) for l in Ls for p in Ps]
    comps = heads + mlps
    suff = batch_ld(a, P, [[(kd, l, i, p, 1)] for kd, l, i, p in comps], [A, B], [], te, to, cf["batch"])
    nec = batch_ld(a, P, [[(kd, l, i, p, 0)] for kd, l, i, p in comps], [A, B], ed, te, to, cf["batch"])
    exact = {(kd, l, i, p - P.n): ((s - ldA) / F, (ldB - x) / F) for (kd, l, i, p), s, x in zip(comps, suff, nec)}
    att = neuron_attribution(a, P, A, B, te, to, Ls, Ps)
    nattr = {}
    for l in Ls:
        v = att[l] / F                                                             # [len(Ps), n]
        flat = v.flatten()
        top = flat.abs().topk(min(2048, flat.numel())).indices.tolist()
        for t in top:
            pi, i = divmod(t, v.shape[1])
            nattr[("neuron", l, i, Ps[pi] - P.n)] = float(v[pi, i])
    return dict(A=A, B=B, P=P, ed=ed, te=te, to=to, ldA=ldA, ldB=ldB, F=F, react=react, exact=exact, nattr=nattr,
                Ls=Ls, Ps=Ps)


def set_rows(S, n, src):
    return [(kd, l, i, n + off, src) for kd, l, i, off in S]


def eval_sets(c: Ctx, tr, sets):
    """Mean over nothing: sufficiency and necessity shares of each set on one traced swap."""
    from wsb.swap import batch_ld
    a, P = c.arch, tr["P"]
    sets = [[x for x in S if 0 <= P.n + x[3] < P.n] for S in sets]
    s = batch_ld(a, P, [set_rows(S, P.n, 1) for S in sets], [tr["A"], tr["B"]], [], tr["te"], tr["to"], c.cfg["s4"]["batch"])
    x = batch_ld(a, P, [set_rows(S, P.n, 0) for S in sets], [tr["A"], tr["B"]], tr["ed"], tr["te"], tr["to"], c.cfg["s4"]["batch"])
    return [(si - tr["ldA"]) / tr["F"] for si in s], [(tr["ldB"] - xi) / tr["F"] for xi in x]


def matched(c: Ctx, S, rng, n_neurons_by_layer):
    out, used = [], set(S)
    for kd, l, i, off in S:
        if kd == "head":
            pool = [h for h in range(c.arch.head_layout(l)[1]) if ("head", l, h, off) not in used]
            if not pool:
                pool = list(range(c.arch.head_layout(l)[1]))
        else:
            pool = None
        for _ in range(200):
            j = rng.choice(pool) if pool is not None else rng.randrange(n_neurons_by_layer[l])
            y = (kd, l, j, off)
            if y not in used:
                break
        used.add(y)
        out.append(y)
    return out


def build_carriers(c: Ctx, traces):
    """Question-level carrier set from its flipping swaps' traces."""
    cf = c.cfg["s4"]
    hs = collections.defaultdict(float)
    ns = collections.defaultdict(float)
    for tr in traces:
        for key, (s, _) in tr["exact"].items():
            if key[0] == "head":
                hs[key] += s / len(traces)
        for key, v in tr["nattr"].items():
            ns[key] += v / len(traces)
    hr = sorted(hs, key=lambda x: -hs[x])[:32]
    nr = sorted(ns, key=lambda x: -ns[x])[:512]
    order, hi, ni = [], 0, 0
    while hi < len(hr) or ni < len(nr):                 # merge by estimated share; neurons in blocks of 32
        nb = nr[ni:ni + 32]
        sh = hs[hr[hi]] if hi < len(hr) else -1e9
        sn = sum(ns[x] for x in nb) if nb else -1e9
        if sh >= sn:
            order.append([hr[hi]])
            hi += 1
        else:
            order.append(nb)
            ni += 32
    prefixes, cur = [], []
    for step in order:
        cur = cur + step
        prefixes.append(list(cur))
    suff = np.zeros(len(prefixes))
    for tr in traces:
        s, _ = eval_sets(c, tr, prefixes)
        suff += np.array(s) / len(traces)
    hit = [i for i, x in enumerate(suff) if x >= 0.5]
    best = hit[0] if hit else len(prefixes) - 1
    # exact checks of the top neurons in groups of 32
    groups = [nr[i:i + 32] for i in range(0, len(nr), 32)]
    gx = np.zeros(len(groups))
    for tr in traces:
        s, _ = eval_sets(c, tr, groups)
        gx += np.array(s) / len(traces)
    return dict(carriers=prefixes[best], prefix_sufficiency=suff.tolist(), reached=bool(hit), head_rank=hr,
                head_share={key_str(x): hs[x] for x in hr}, neuron_groups_attr=[sum(ns[x] for x in g) for g in groups],
                neuron_groups_exact=gx.tolist())


def labels(c: Ctx, tr, S, swapped, k, pt, layers):
    from wsb.swap import relay_share
    a = c.arch
    out = {}
    for kd, l, i, off in S:
        p = tr["P"].n + off
        if kd == "head":
            if a.head_kind(l) in ("full", "gpt2"):
                out[(kd, l, i, off)] = ("relay_share", relay_share(a, tr["A"], tr["B"], l, i, p, swapped))
            else:
                out[(kd, l, i, off)] = ("linear", None)
        elif kd == "neuron":
            from wsb.swap import move_dir
            ll = min(l, a.n_layers - 1)
            dvec = move_dir(a, pt["partner"], ll) - move_dir(a, c.Q[k]["bridge"][0], ll)
            dw = float(tr["B"]["N"][l][p, i] - tr["A"]["N"][l][p, i]) * a.mlp(l).Wd[:, i]
            out[(kd, l, i, off)] = ("amplify_proj", float(dw @ dvec))
    return out


def stage_s4(c: Ctx, mode="window"):
    cf = c.cfg["s4"]
    s1 = c.j("s1.json")
    s2 = c.j("s2.json") if (c.out / "s2.json").exists() else {}
    kept = c.kept("tier1")
    rng = random.Random(c.cfg["seed"] + 4)
    tag = "" if mode == "window" else "_single"
    carriers = json.load(open(c.out / f"carriers{tag}.json")) if (c.out / f"carriers{tag}.json").exists() else {}
    for k in s1["usable"]:
        if k in carriers:
            log("S4", k, "done already")
            continue
        if mode == "single" and not s2.get(k, {}).get("single_layer"):
            continue
        layers = c.window(k) if mode == "window" else [s2[k]["best_layer"]]
        text = c.text(k)
        P, pos = chosen_positions(c, k, text)
        traces, srows = [], []
        t0 = time.time()
        for pt in kept[k]:
            r = swap_once(c, k, pt["partner"], pt["expected"], text, pos, layers)
            if not r["flips"] and not c.dev:
                continue
            tr = trace_swap(c, k, pt, text, pos, layers)
            tr["partner"] = pt
            traces.append(tr)
            log("S4", k, mode, pt["partner"], f"F={tr['F']:.2f} traced in {time.time() - t0:.0f}s")
        if not traces:
            carriers[k] = dict(note="no flipping swap")
            json.dump(carriers, open(c.out / f"carriers{tag}.json", "w"), indent=1)
            continue
        # S3: reaction map (mean over swaps) and top components
        rm = collections.defaultdict(lambda: collections.defaultdict(float))
        for tr in traces:
            for x in tr["react"]:
                for f in ("heads", "neurons", "mlp"):
                    rm[(x["layer"], x["offset"])][f] += x[f] / len(traces)
        write_csv(c.out / f"s3_reaction{tag}_{k}.csv",
                  [dict(layer=l, offset=o, kind=c.arch.head_kind(l), **v) for (l, o), v in sorted(rm.items())])
        # exact per-component shares, mean over swaps
        ex = collections.defaultdict(lambda: [0.0, 0.0])
        for tr in traces:
            for key, (s, x) in tr["exact"].items():
                ex[key][0] += s / len(traces)
                ex[key][1] += x / len(traces)
        write_csv(c.out / f"s4_exact{tag}_{k}.csv",
                  [dict(component=key_str(key), kind=key[0], layer=key[1], index=key[2], offset=key[3],
                        sufficiency=v[0], necessity=v[1]) for key, v in sorted(ex.items(), key=lambda kv: -kv[1][0])])
        bc = build_carriers(c, traces)
        S = bc["carriers"]
        nn_ = {l: c.arch.n_neurons(l) for l in range(c.arch.n_layers)}
        ctrls = [matched(c, S, rng, nn_) for _ in range(cf["n_controls"])]
        suf = np.zeros(1 + len(ctrls))
        nec = np.zeros(1 + len(ctrls))
        lab = collections.defaultdict(list)
        for tr in traces:
            s, x = eval_sets(c, tr, [S] + ctrls)
            suf += np.array(s) / len(traces)
            nec += np.array(x) / len(traces)
            for key, (lname, v) in labels(c, tr, S, pos, k, tr["partner"], layers).items():
                lab[key].append((lname, v))
        crow = []
        for key in S:
            ls = lab[key]
            lname = ls[0][0] if ls else ""
            vals = [v for _, v in ls if v is not None and not (isinstance(v, float) and math.isnan(v))]
            mv = float(np.mean(vals)) if vals else None
            role = ("relay" if mv is not None and mv > 0.5 else "not relay") if lname == "relay_share" else \
                   ("amplify" if mv is not None and mv > 0 else "not amplify") if lname == "amplify_proj" else "linear"
            crow.append(dict(component=key_str(key), kind=key[0], layer=key[1], index=key[2], offset=key[3],
                             label_value=mv, role=role, rank_share=bc["head_share"].get(key_str(key))))
        write_csv(c.out / f"s4_carriers{tag}_{k}.csv", crow)
        res = dict(swaps=[tr["partner"]["partner"] for tr in traces], flips=[tr["F"] for tr in traces],
                   carriers=[key_str(x) for x in S], n_heads=sum(x[0] == "head" for x in S),
                   n_neurons=sum(x[0] == "neuron" for x in S), reached_half=bc["reached"],
                   sufficiency=float(suf[0]), necessity=float(nec[0]),
                   ctrl_sufficiency_p95=float(np.quantile(suf[1:], 0.95)), ctrl_necessity_p95=float(np.quantile(nec[1:], 0.95)),
                   ctrl_sufficiency_median=float(np.median(suf[1:])), ctrl_necessity_median=float(np.median(nec[1:])),
                   prefix_sufficiency=bc["prefix_sufficiency"], neuron_groups_attr=bc["neuron_groups_attr"],
                   neuron_groups_exact=bc["neuron_groups_exact"], head_share=bc["head_share"],
                   n_relay=sum(r["role"] == "relay" for r in crow),
                   n_softmax_heads=sum(r["role"] in ("relay", "not relay") for r in crow),
                   n_linear_heads=sum(r["role"] == "linear" for r in crow),
                   n_amplify=sum(r["role"] == "amplify" for r in crow), seconds=time.time() - t0)
        res["real"] = res["sufficiency"] > res["ctrl_sufficiency_p95"] and res["necessity"] > res["ctrl_necessity_p95"]
        carriers[k] = res
        json.dump(carriers, open(c.out / f"carriers{tag}.json", "w"), indent=1)
        log("S4", k, mode, rnd({kk: v for kk, v in res.items() if not isinstance(v, (list, dict))}))


def light_trace(c: Ctx, k, partner, expected, text, pos, layers):
    from wsb.swap import Prompt, move_edits, record
    a = c.arch
    P = Prompt(a, text)
    ed = move_edits(a, c.Q[k]["bridge"][0], partner, layers, pos)
    te, to = c.first_tok(k, expected), c.first_tok(k, c.orig_key(k))
    A, B = record(a, P), record(a, P, ed)
    ldA, ldB = float(A["logits"][te] - A["logits"][to]), float(B["logits"][te] - B["logits"][to])
    return dict(A=A, B=B, P=P, ed=ed, te=te, to=to, ldA=ldA, ldB=ldB, F=ldB - ldA)


def carrier_keys(c: Ctx, k, tag=""):
    j = c.j(f"carriers{tag}.json").get(k, {})
    return [key_parse(s) for s in j.get("carriers", [])]


def patch_test(c: Ctx, traces, S, rng, n_controls):
    """Mean sufficiency and necessity of S over traces, and of n_controls matched random sets."""
    nn_ = {l: c.arch.n_neurons(l) for l in range(c.arch.n_layers)}
    ctrls = [matched(c, S, rng, nn_) for _ in range(n_controls)]
    suf, nec = np.zeros(1 + n_controls), np.zeros(1 + n_controls)
    for tr in traces:
        s, x = eval_sets(c, tr, [S] + ctrls)
        suf += np.array(s) / len(traces)
        nec += np.array(x) / len(traces)
    return dict(sufficiency=float(suf[0]), necessity=float(nec[0]),
                ctrl_sufficiency_p95=float(np.quantile(suf[1:], 0.95)), ctrl_necessity_p95=float(np.quantile(nec[1:], 0.95)),
                ctrl_sufficiency_median=float(np.median(suf[1:])), ctrl_necessity_median=float(np.median(nec[1:])))


# ---- S5 --------------------------------------------------------------------------------------------

def stage_s5(c: Ctx):
    from wsb.swap import Prompt, batch_ld, record
    a, cf = c.arch, c.cfg["s5"]
    s1 = c.j("s1.json")
    kept = c.kept("tier1")
    rng = random.Random(c.cfg["seed"] + 5)
    rows, out = [], {}
    for k in [q for q in s1["usable"] if q in c.qs]:
        S = carrier_keys(c, k)
        if not S:
            continue
        ids = sorted({(kd, l, i) for kd, l, i, _ in S})
        text = c.text(k)
        PA = Prompt(a, text)
        A = record(a, PA)
        nq = []
        for pt in kept[k]:
            nat = c.natural.get(k, {}).get(pt["partner"])
            if not nat:
                continue
            tc = c.text(k, nat)
            pc = candidate_probs(c, k, tc)
            okk = pc.get(pt["expected"], 0.0) >= 0.5 or c.dev
            r = dict(question=k, partner=pt["partner"], expected=pt["expected"], P_expected_natural=pc.get(pt["expected"], 0.0),
                     kept=okk)
            if not okk:
                rows.append(r)
                continue
            C = record(a, Prompt(a, tc))
            te, to = c.first_tok(k, pt["expected"]), c.first_tok(k, c.orig_key(k))
            ldA, ldC = float(A["logits"][te] - A["logits"][to]), float(C["logits"][te] - C["logits"][to])
            F = ldC - ldA
            last = PA.n - 1
            # source aligned to A: A's values with the last position taken from run C
            src = {key: {l: v.clone() for l, v in A[key].items()} for key in ("Z", "N", "M")}
            for key in src:
                for l in src[key]:
                    src[key][l][last] = C[key][l][-1]

            def share(sets):
                ld = batch_ld(a, PA, [[(kd, l, i, last, 1) for kd, l, i in s] for s in sets], [A, src], [], te, to,
                              c.cfg["s4"]["batch"])
                return [(x - ldA) / F for x in ld]
            ctrl = []
            for _ in range(cf["n_controls"]):
                m = matched(c, [(kd, l, i, -1) for kd, l, i in ids], rng, {l: a.n_neurons(l) for l in range(a.n_layers)})
                ctrl.append([(kd, l, i) for kd, l, i, _ in m])
            sh = share([ids] + ctrl)
            # carriers of the natural pair: heads exact at the last position, neurons by attribution
            heads = [("head", l, h) for l in range(a.n_layers) for h in range(a.head_layout(l)[1])]
            hsh = share([[x] for x in heads])
            from wsb.swap import neuron_attribution
            att = neuron_attribution(a, PA, A, src, te, to, list(range(a.n_layers)), [last])
            ns = {("neuron", l, i): float(v) / F for l in att for i, v in enumerate(att[l][0].tolist())}
            hr = [heads[i] for i in np.argsort(-np.array(hsh))[:32]]
            nr = sorted(ns, key=lambda x: -ns[x])[:512]
            order, hi, ni = [], 0, 0
            hsd = dict(zip(heads, hsh))
            while hi < len(hr) or ni < len(nr):
                nb = nr[ni:ni + 32]
                if (hsd[hr[hi]] if hi < len(hr) else -1e9) >= (sum(ns[x] for x in nb) if nb else -1e9):
                    order.append([hr[hi]])
                    hi += 1
                else:
                    order.append(nb)
                    ni += 32
            prefixes, cur = [], []
            for st in order:
                cur = cur + st
                prefixes.append(list(cur))
            ps = share(prefixes)
            hit = [i for i, x in enumerate(ps) if x >= 0.5]
            natS = prefixes[hit[0] if hit else len(prefixes) - 1]
            jac = len(set(natS) & set(ids)) / len(set(natS) | set(ids))
            r.update(LD_A=ldA, LD_C=ldC, flip=F, carrier_share=sh[0], ctrl_p95=float(np.quantile(sh[1:], 0.95)),
                     ctrl_median=float(np.median(sh[1:])), beats_controls=sh[0] > float(np.quantile(sh[1:], 0.95)),
                     natural_carriers=len(natS), natural_reached_half=bool(hit), jaccard_with_swap_carriers=jac,
                     natural_heads=" ".join(f"H{l}.{i}" for kd, l, i in natS if kd == "head"))
            rows.append(r)
            nq.append(r)
            log("S5", k, pt["partner"], rnd({kk: v for kk, v in r.items() if kk != "natural_heads"}))
        out[k] = dict(n_pairs=len(nq), n_beat=sum(r["beats_controls"] for r in nq),
                      reads_like_real=bool(nq) and sum(r["beats_controls"] for r in nq) >= len(nq) / 2)
        write_csv(c.out / "s5.csv", rows)
        json.dump(out, open(c.out / "s5.json", "w"), indent=1)
    log("S5", out)


# ---- S6 --------------------------------------------------------------------------------------------

def stage_s6(c: Ctx):
    cf = c.cfg["s4"]
    s1 = c.j("s1.json")
    kept = c.kept("tier1")
    car = c.j("carriers.json")
    usable = [k for k in s1["usable"] if car.get(k, {}).get("carriers")]
    need = math.ceil((len(usable) - 1) / 2)
    rng = random.Random(c.cfg["seed"] + 6)
    rows, out = [], {}
    from wsb.swap import Prompt
    for k in [q for q in usable if q in c.qs]:
        cnt = collections.Counter(x for o in usable if o != k for x in set(carrier_keys(c, o)))
        S = sorted(x for x, m in cnt.items() if m >= need)
        text = c.text(k)
        P, pos = chosen_positions(c, k, text)
        traces = [light_trace(c, k, pt["partner"], pt["expected"], text, pos, c.window(k))
                  for pt in kept[k] if pt["partner"] in car[k]["swaps"]]
        r = dict(question=k, shared_size=len(S), shared_heads=" ".join(key_str(x) for x in S if x[0] == "head"),
                 shared_neurons=sum(x[0] == "neuron" for x in S),
                 overlap_with_own=len(set(S) & set(carrier_keys(c, k))))
        if S and traces:
            r.update(patch_test(c, traces, S, rng, cf["n_controls"]))
            r["passes"] = r["sufficiency"] > r["ctrl_sufficiency_p95"] and r["necessity"] > r["ctrl_necessity_p95"]
            # hop-2: move edit at the written-out word, every tier-1 partner
            t2 = c.text(k, c.Q[k]["hop2"])
            P2 = Prompt(c.arch, t2)
            wpos = P2.positions_of(c.Q[k]["bridge"][0])
            h2 = [light_trace(c, k, pt["partner"], pt["expected"], t2, wpos, c.window(k)) for pt in kept[k]]
            h2 = [t for t in h2 if abs(t["F"]) > 1e-6]
            if h2:
                hr = patch_test(c, h2, S, rng, cf["n_controls"])
                r.update({f"hop2_{kk}": v for kk, v in hr.items()})
                r["hop2_mean_flip"] = float(np.mean([t["F"] for t in h2]))
        else:
            r["passes"] = False
        rows.append(r)
        log("S6", k, rnd({kk: v for kk, v in r.items() if kk != "shared_heads"}))
        write_csv(c.out / "s6.csv", rows)
    n_pass = sum(bool(r["passes"]) for r in rows)
    out = dict(usable=usable, shared_min=need, n_passing=n_pass,
               shared_mechanism=bool(usable) and n_pass >= math.ceil(2 * len(usable) / 3))
    json.dump(out, open(c.out / "s6.json", "w"), indent=1)
    log("S6 verdict", out)


# ---- S7 --------------------------------------------------------------------------------------------

def stage_s7(c: Ctx):
    s1 = c.j("s1.json")
    car = c.j("carriers.json")
    s6 = {r["question"]: r for r in csv.DictReader(open(c.out / "s6.csv"))} if (c.out / "s6.csv").exists() else {}
    rows, out = [], {}
    for k in [q for q in s1["usable"] if q in c.qs]:
        S = carrier_keys(c, k)
        if not S:
            continue
        text = c.text(k)
        P, pos = chosen_positions(c, k, text)
        sh = [key_parse(x) for x in (s6.get(k, {}).get("shared_heads") or "").split()]
        # the shared set's neurons are not in s6.csv; rebuild the set as S6 did
        usable = [q for q in s1["usable"] if car.get(q, {}).get("carriers")]
        need = math.ceil((len(usable) - 1) / 2)
        cnt = collections.Counter(x for o in usable if o != k for x in set(carrier_keys(c, o)))
        shared = sorted(x for x, m in cnt.items() if m >= need)
        for tier in ("tier1", "tier2", "tier3"):
            for pt in c.kept(tier)[k]:
                r0 = swap_once(c, k, pt["partner"], pt["expected"], text, pos, c.window(k))
                r = dict(question=k, tier=tier, partner=pt["partner"], distance=pt["distance"], **r0)
                if r0["flips"]:
                    tr = light_trace(c, k, pt["partner"], pt["expected"], text, pos, c.window(k))
                    sets = [S] + ([shared] if shared else [])
                    s, _ = eval_sets(c, tr, sets)
                    r["carrier_sufficiency"] = s[0]
                    if shared:
                        r["shared_sufficiency"] = s[1]
                rows.append(r)
                log("S7", k, tier, pt["partner"], rnd(r))
        write_csv(c.out / "s7.csv", rows)
        m = {t: [r["carrier_sufficiency"] for r in rows if r["question"] == k and r["tier"] == t and "carrier_sufficiency" in r]
             for t in ("tier1", "tier2", "tier3")}
        mean = {t: (float(np.mean(v)) if v else None) for t, v in m.items()}
        if mean["tier3"] is not None and mean["tier3"] >= 0.5:
            label = "general"
        elif mean["tier1"] is not None and mean["tier1"] >= 0.5 and all(
                mean[t] is None or mean[t] < 0.5 for t in ("tier2", "tier3")):
            label = "local"
        else:
            label = "graded"
        out[k] = dict(mean_carrier_sufficiency=mean, n_flipping={t: len(v) for t, v in m.items()}, label=label)
        json.dump(out, open(c.out / "s7.json", "w"), indent=1)
    log("S7", out)


def _f(x, n=3):
    if x in (None, ""):
        return "–"
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def _table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(x).replace("|", "/") for x in r) + " |" for r in rows])


def stage_summary(c: Ctx):
    o = c.out
    rd = lambda n: list(csv.DictReader(open(o / n))) if (o / n).exists() else []  # noqa: E731
    jd = lambda n: json.load(open(o / n)) if (o / n).exists() else None  # noqa: E731
    md = [f"# Experiment 003 on {c.model_name}: tables", "", "Generated by `run.py --stages summary`.", ""]
    pr = rd("partners.csv")
    md += ["## Partners", "", _table(["question", "tier", "partner", "piece", "expected", "P", "distance (cos at L*)", "kept"],
                                     [[r["question"], r["tier"], r["partner"], r["piece"], r["expected"], _f(r["P_expected"]),
                                       _f(r["distance_cos"]), r["kept"]] for r in pr]), ""]
    s1 = jd("s1.json")
    if s1:
        rows = rd("s1.csv")
        md += ["## S1: where to swap (window mode, tier 1)", "", _table(
            ["set", "flip rate", "mean flip"] + c.qs,
            [[s, _f(s1["flip_rate"][s]), _f(s1["mean_flip"][s], 2)] +
             [_f(s1["per_question_flip_rate"][k][s], 2) for k in c.qs] for s in "abcd"]), "",
            f"**Choice:** set {s1['choice']}. **Usable questions:** {', '.join(s1['usable']) or 'none'}.", ""]
    s2 = jd("s2.json")
    if s2:
        md += ["## S2: one layer at a time", "", _table(
            ["question", "best layer", "single-layer tracing", "flip rate by layer", "mean flip by layer"],
            [[k, v["best_layer"], v["single_layer"], " ".join(f"{l}:{_f(x, 2)}" for l, x in v["flip_rate"].items()),
              " ".join(f"{l}:{_f(x, 1)}" for l, x in v["mean_flip"].items())] for k, v in s2.items()]), ""]
    car = jd("carriers.json")
    if car:
        md += ["## S4: carrier sets (window mode)", "", _table(
            ["question", "swaps", "heads", "neurons", "reached 0.5", "sufficiency (ctrl p95)", "necessity (ctrl p95)", "real",
             "relay / softmax heads", "linear heads", "amplify neurons"],
            [[k, len(v.get("swaps", [])), v.get("n_heads"), v.get("n_neurons"), v.get("reached_half"),
              f"{_f(v.get('sufficiency'))} ({_f(v.get('ctrl_sufficiency_p95'))})",
              f"{_f(v.get('necessity'))} ({_f(v.get('ctrl_necessity_p95'))})", v.get("real"),
              f"{v.get('n_relay')} / {v.get('n_softmax_heads')}", v.get("n_linear_heads"), v.get("n_amplify")]
             for k, v in car.items()]), ""]
        for k in car:
            cr = rd(f"s4_carriers_{k}.csv")
            hs = [r for r in cr if r["kind"] == "head"]
            md += [f"Carrier heads, {k}: " + (", ".join(f"{r['component']} ({r['role']}, {_f(r['rank_share'], 2)})" for r in hs)
                                              or "none"), ""]
            ex = rd(f"s4_exact_{k}.csv")[:10]
            md += [f"Top exact components, {k} (sufficiency / necessity): " +
                   ", ".join(f"{r['component']} {_f(r['sufficiency'], 2)}/{_f(r['necessity'], 2)}" for r in ex), ""]
    s5 = rd("s5.csv")
    if s5:
        md += ["## S5: natural check", "", _table(
            ["question", "partner", "P natural", "kept", "flip C-A", "carrier share (ctrl p95)", "beats", "natural carriers",
             "Jaccard with swap carriers"],
            [[r["question"], r["partner"], _f(r["P_expected_natural"]), r["kept"], _f(r.get("flip"), 2),
              f"{_f(r.get('carrier_share'))} ({_f(r.get('ctrl_p95'))})", r.get("beats_controls", "–"),
              r.get("natural_carriers", "–"), _f(r.get("jaccard_with_swap_carriers"))] for r in s5]), "",
            f"**Verdict per question:** {jd('s5.json')}", ""]
    s6 = rd("s6.csv")
    if s6:
        md += ["## S6: shared across bridges", "", _table(
            ["question", "shared size (heads)", "neurons", "sufficiency (p95)", "necessity (p95)", "passes",
             "hop-2 flip", "hop-2 sufficiency (p95)", "hop-2 necessity (p95)"],
            [[r["question"], f"{r['shared_size']} ({r['shared_heads'] or '–'})", r["shared_neurons"],
              f"{_f(r.get('sufficiency'))} ({_f(r.get('ctrl_sufficiency_p95'))})",
              f"{_f(r.get('necessity'))} ({_f(r.get('ctrl_necessity_p95'))})", r["passes"], _f(r.get("hop2_mean_flip"), 2),
              f"{_f(r.get('hop2_sufficiency'))} ({_f(r.get('hop2_ctrl_sufficiency_p95'))})",
              f"{_f(r.get('hop2_necessity'))} ({_f(r.get('hop2_ctrl_necessity_p95'))})"] for r in s6]), "",
            f"**Verdict:** {jd('s6.json')}", ""]
    s7 = rd("s7.csv")
    if s7:
        md += ["## S7: tiers", "", _table(
            ["question", "tier", "partner", "distance", "flip", "flips", "carrier sufficiency", "shared sufficiency"],
            [[r["question"], r["tier"], r["partner"], _f(r["distance"]), _f(r["flip"], 2), r["flips"],
              _f(r.get("carrier_sufficiency")), _f(r.get("shared_sufficiency"))] for r in s7]), "",
            f"**Labels:** {jd('s7.json')}", ""]
    (o / "tables.md").write_text("\n".join(md))
    log("wrote tables.md")


def stage_s8(c: Ctx):
    stage_s4(c, "single")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--stages", nargs="+", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these questions")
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
