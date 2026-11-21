"""Experiment 002: which heads and MLP neurons carry the consulted bridges, and are they shared?

  B0  reproduce the saved scores                  results/<model>/b0_<dtype>.csv
  B1  in-context MLP gain on the bridge; SVD      results/<model>/b1.csv, b1_svd.csv
  B2  carriers of each bridge, causal check       results/<model>/b2.csv, carriers.json
  B3  shared or separate                          results/<model>/b3_*.csv, b3.json
  summary                                         results/<model>/summary.md, verdicts.json

  python run.py --dtype bfloat16 --stages b0
  python run.py --dtype float32 --stages b0 b1 b2 b3 summary
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import sys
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


def cname(c):
    return f"{'H' if c[0] == 'head' else 'N'}{c[1]}.{c[2]}"


def parse(s):
    k, rest = s[0], s[1:]
    l, i = rest.split(".")
    return ("head" if k == "H" else "neuron", int(l), int(i))


# GPT-2 development set: factual one-hop prompts standing in for the questions (pipeline test only)
def dev_questions():
    def q(key, role, user, bridge, ans):
        return key, dict(key=key, role=role, user=user, bridge=[bridge], forms=[ans], answer_dirs=[ans, "@" + ans],
                         q_start="The", hop2=user, same_kind=["Spain", "Brazil"], noise="table river window".split(),
                         P_base=None, needed_early=None, bridge_onset=2, answer_onset=8, profile={})
    caps = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Germany", "Berlin"), ("England", "London"),
            ("Russia", "Moscow")]
    Q = dict(q(c.lower(), "positive", f"The capital city of {c} is the city of", c, a) for c, a in caps)
    Q.update(dict([q("sky", "bystander", "The colour of the clear sky is", "sky", "blue"),
                   q("grass", "bystander", "The colour of fresh grass is", "grass", "green"),
                   q("snow", "bystander", "The colour of fresh snow is", "snow", "white")]))
    return Q


class Ctx:
    def __init__(self, model, dtype):
        from wsb.load import load
        self.cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.model_name, self.dtype = model, dtype
        self.out = HERE / "results" / model
        self.out.mkdir(parents=True, exist_ok=True)
        log("loading", model, dtype)
        self.arch = load(model, dtype)
        if model == "gpt2":
            self.Q = dev_questions()
        else:
            from wsb.questions import QUESTIONS
            self.Q = QUESTIONS
        self.pos = [k for k, q in self.Q.items() if q["role"] == "positive"]
        self.bys = [k for k, q in self.Q.items() if q["role"] == "bystander"]

    def text(self, q, which="user"):
        from wsb.bridges import chat, encode, positions_from
        t = chat(self.arch.tok, q[which])
        return t, positions_from(self.arch.tok, t, q["q_start"]) if which == "user" else None, len(encode(self.arch.tok, t))

    def window(self, q):
        if q["bridge_onset"] is None:
            return []
        return list(range(q["bridge_onset"], q["answer_onset"]))


# ---- B0 --------------------------------------------------------------------------------------------

def stage_b0(c: Ctx):
    from wsb.bridges import answer_prob, drop, remove_words, windows, with_edits
    a, tol = c.arch, c.cfg["b0"]["tolerance"]
    rows = []
    wins = windows(a.n_layers)
    for k in c.pos + c.bys:
        q = c.Q[k]
        text, pos, n = c.text(q)
        base = answer_prob(a, text, q["forms"])
        prof = {w[0]: drop(base, answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], w, pos))))
                for w in wins}
        early = [w[0] for w in wins if w[-1] < q["answer_onset"]]
        ne = max(prof[s] for s in early) if early else None
        win = c.window(q)
        wd = drop(base, answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], win, pos)))) if win else None
        r = dict(question=k, role=q["role"], P_base=base, P_base_saved=q["P_base"], needed_early=ne,
                 needed_early_saved=q["needed_early"], window=f"{win[0]}-{win[-1]}" if win else "",
                 window_drop=wd, edit_positions=f"{pos[0]}-{pos[-1]}", n_tokens=n)
        if q["P_base"] is not None:
            r["dP"] = base - q["P_base"]
            r["d_needed_early"] = ne - q["needed_early"] if ne is not None else None
            r["d_window_vs_saved"] = wd - q["needed_early"] if wd is not None else None
            r["profile_max_abs_diff"] = max(abs(prof[s] - q["profile"][s]) for s in prof)
            r["pass"] = abs(r["dP"]) <= tol and (ne is None or abs(r["d_needed_early"]) <= tol)
            r["window_within_tol"] = wd is None or abs(r["d_window_vs_saved"]) <= tol
        for s, d in prof.items():
            r[f"win{s}"] = d
        rows.append(r)
        log("B0", k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()
                       if kk in ("P_base", "P_base_saved", "needed_early", "needed_early_saved", "window_drop", "pass",
                                 "profile_max_abs_diff")})
    write_csv(c.out / f"b0_{c.dtype}.csv", rows)
    ok = all(r.get("pass", True) for r in rows if r["role"] == "positive")
    json.dump(dict(dtype=c.dtype, passes=ok), open(c.out / f"b0_{c.dtype}.json", "w"))
    log("B0 passes" if ok else "B0 FAILS", c.dtype)
    return ok


# ---- B1 --------------------------------------------------------------------------------------------

def stage_b1(c: Ctx):
    from wsb.bridges import encode, probe_tokens
    from wsb.hooks import capture_mlp_inputs
    from wsb.measures import mlp_jacobian, mlp_jvp_norms, random_unit
    a, cf = c.arch, c.cfg["b1"]
    R = random_unit(cf["n_random"], a.d, c.cfg["seed"], a.device)
    rows, srows = [], []
    for k in c.pos:
        q = c.Q[k]
        text, pos, n = c.text(q)
        win = c.window(q)
        ids = torch.tensor([encode(a.tok, text)], device=a.device)
        st = {}
        with torch.no_grad(), capture_mlp_inputs(a, [l + 1 for l in win], st):
            a.model(input_ids=ids)
        words = ([("bridge", w) for w in q["bridge"]] + [("same_kind", w) for w in q["same_kind"]]
                 + [("noise", w) for w in q["noise"]])
        tid = {w: probe_tokens(a.tok, w)[0] for _, w in words}
        bridge_ids = sorted({t for w in q["bridge"] for t in probe_tokens(a.tok, w)})
        for l in win:
            mlp = a.mlp(l + 1)
            X = st[l + 1][0, pos].float()
            V = a.lens_vectors(l, [tid[w] for _, w in words])
            unit_ = float(mlp_jvp_norms(mlp, X, R).mean(0).median())
            g = (mlp_jvp_norms(mlp, X, V).mean(0) / unit_).tolist()
            r = dict(question=k, layer=l)
            for (kind, w), x in zip(words, g):
                r[f"{kind}:{w}"] = x
            b = [x for (kind, _), x in zip(words, g) if kind == "bridge"]
            sk = [x for (kind, _), x in zip(words, g) if kind == "same_kind"]
            nz = [x for (kind, _), x in zip(words, g) if kind == "noise"]
            r.update(bridge=b[0], same_kind_max=max(sk), same_kind_median=float(np.median(sk)),
                     noise_max=max(nz), noise_median=float(np.median(nz)),
                     bridge_rank_among_all=1 + sum(x > b[0] for x in sk + nz))
            rows.append(r)
            # local Jacobian at each edit position: top right singular vectors, read through the lens at l
            Jm = mlp_jacobian(mlp, X)                                       # [P, d_out, d_in]
            with torch.no_grad():
                _, S, Vh = torch.svd_lowrank(Jm, q=cf["svd_q"], niter=cf["svd_niter"])
                U = Vh[..., :cf["svd_k"]].transpose(1, 2)                     # [P, k, d_in]
                lg = a.direction_logits(U.reshape(-1, a.d), l)                # [P*k, V]
                best = None
                for sign in (1, -1):
                    L_ = sign * lg
                    bt = L_[:, bridge_ids]                                    # [P*k, nb]
                    rank = torch.stack([(L_ > bt[:, j:j + 1]).sum(-1) for j in range(len(bridge_ids))], -1)
                    rk = rank.min(-1).values.reshape(len(pos), cf["svd_k"])   # [P, k]
                    best = rk if best is None else torch.minimum(best, rk)
            per_pos = best.min(-1).values                                     # best over the 10 vectors
            for pi, p in enumerate(pos):
                srows.append(dict(question=k, layer=l, position=p, last=p == n - 1, best_rank=int(per_pos[pi]),
                                  best_vector=int(best[pi].argmin()), top_sv=float(S[pi, 0])))
            log("B1", k, l, f"bridge gain {b[0]:.2f} kind max {max(sk):.2f} noise max {max(nz):.2f}",
                f"best SVD rank {int(per_pos.min())} (last pos {int(per_pos[-1])})")
    write_csv(c.out / "b1.csv", rows)
    write_csv(c.out / "b1_svd.csv", srows)


# ---- B2 --------------------------------------------------------------------------------------------

def carrier_test(c: Ctx, k, components, rng, n_controls, exclude):
    from wsb.bridges import answer_prob, rel_change
    from wsb.carriers import bridge_vector, matched_random, zero_ctx
    a, q = c.arch, c.Q[k]
    text, pos, n = c.text(q)
    L = q["answer_onset"] - 1
    v = bridge_vector(a, q, L)
    P0, T0 = answer_prob(a, text, q["forms"], target=(L, v))
    P1, T1 = answer_prob(a, text, q["forms"], zero_ctx(a, components), target=(L, v))
    ctrl = []
    for _ in range(n_controls):
        s = matched_random(a, components, rng, exclude=exclude)
        Pc, Tc = answer_prob(a, text, q["forms"], zero_ctx(a, s), target=(L, v))
        ctrl.append((rel_change(P0, Pc), rel_change(T0, Tc)))
    cp, ct = np.array([x[0] for x in ctrl]), np.array([x[1] for x in ctrl])
    return dict(P0=P0, T0=T0, P_drop=rel_change(P0, P1), T_drop=rel_change(T0, T1),
                ctrl_P_p95=float(np.quantile(cp, 0.95)), ctrl_T_p95=float(np.quantile(ct, 0.95)),
                ctrl_P_median=float(np.median(cp)), ctrl_T_median=float(np.median(ct)))


def stage_b2(c: Ctx):
    from wsb.bridges import answer_prob, drop, remove_words, with_edits
    from wsb.carriers import attribute, bridge_vector, top_set
    a, cf = c.arch, c.cfg["b2"]
    rng = random.Random(c.cfg["seed"])
    rows, sets = [], {}
    for k in c.pos + c.bys:
        q = c.Q[k]
        text, pos, n = c.text(q)
        L = q["answer_onset"] - 1
        v = bridge_vector(a, q, L)
        at = attribute(a, text, L, v)
        S = top_set(at["attr"], cf["n_heads"], cf["n_neurons"])
        sets[k] = dict(target_layer=L, target=at["target"], components=[cname(x) for x in S],
                       attributions=[at["attr"][x] for x in S],
                       head_attr_rank1=max(v_ for kk, v_ in at["attr"].items() if kk[0] == "head"),
                       total_head_attr=sum(v_ for kk, v_ in at["attr"].items() if kk[0] == "head"),
                       total_neuron_attr=sum(v_ for kk, v_ in at["attr"].items() if kk[0] == "neuron"))
        t = carrier_test(c, k, S, rng, cf["n_controls"], exclude=S)
        win = c.window(q)
        base = answer_prob(a, text, q["forms"])
        bd = drop(base, answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], win, pos)))) if win else None
        heads = [x for x in S if x[0] == "head"]
        r = dict(question=k, role=q["role"], target_layer=L, **t, bridge_removal_drop=bd,
                 pass_T=t["T_drop"] > t["ctrl_T_p95"], pass_P=t["P_drop"] > t["ctrl_P_p95"],
                 heads=" ".join(cname(x) for x in heads),
                 neuron_layers=" ".join(f"{l}:{m}" for l, m in sorted(
                     collections.Counter(x[1] for x in S if x[0] == "neuron").items())))
        r["passes_B2"] = r["pass_T"] and r["pass_P"]
        rows.append(r)
        log("B2", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in r.items()
                       if kk in ("T0", "T_drop", "ctrl_T_p95", "P0", "P_drop", "ctrl_P_p95", "bridge_removal_drop", "passes_B2", "heads")})
        json.dump(sets, open(c.out / "carriers.json", "w"), indent=1)
        write_csv(c.out / "b2.csv", rows)


# ---- B3 --------------------------------------------------------------------------------------------

def stage_b3(c: Ctx):
    from wsb.bridges import answer_prob, chat, rel_change
    from wsb.carriers import jaccard, matched_random, null_jaccard, zero_ctx
    a, cf = c.arch, c.cfg["b3"]
    rng = random.Random(c.cfg["seed"] + 3)
    sets = {k: [parse(s) for s in v["components"]] for k, v in json.load(open(c.out / "carriers.json")).items()}
    b2 = {r["question"]: r for r in csv.DictReader(open(c.out / "b2.csv"))}
    # (a) overlap matrix and its null
    arows = []
    for i, x in enumerate(c.pos):
        for y in c.pos[i + 1:]:
            r = dict(a=x, b=y)
            for label, kinds in [("all", ("head", "neuron")), ("heads", ("head",)), ("neurons", ("neuron",))]:
                A = [s for s in sets[x] if s[0] in kinds]
                B = [s for s in sets[y] if s[0] in kinds]
                obs = jaccard(A, B)
                null = null_jaccard(a, A, B, rng, cf["null_draws"], kinds)
                r.update({f"{label}_jaccard": obs, f"{label}_null_mean": float(null.mean()),
                          f"{label}_null_p95": float(np.quantile(null, 0.95)),
                          f"{label}_p": float((1 + (null >= obs).sum()) / (1 + len(null))),
                          f"{label}_shared": len(set(A) & set(B))})
            arows.append(r)
            log("B3a", x, y, round(r["all_jaccard"], 4), "null", round(r["all_null_mean"], 4), "p", round(r["all_p"], 4))
    write_csv(c.out / "b3_overlap.csv", arows)
    # (b) leave one out
    brows = []
    for k in c.pos:
        q = c.Q[k]
        others = [o for o in c.pos if o != k]
        count = {}
        for o in others:
            for s in set(sets[o]):
                count[s] = count.get(s, 0) + 1
        shared = sorted(s for s, m in count.items() if m >= cf["shared_min"])
        text, pos, n = c.text(q)
        t2 = chat(a.tok, q["hop2"])
        r = dict(question=k, shared_size=len(shared), shared_heads=" ".join(cname(s) for s in shared if s[0] == "head"),
                 shared_neurons=sum(1 for s in shared if s[0] == "neuron"))
        if shared:
            P0, H0 = answer_prob(a, text, q["forms"]), answer_prob(a, t2, q["forms"])
            d2 = rel_change(P0, answer_prob(a, text, q["forms"], zero_ctx(a, shared)))
            dh = rel_change(H0, answer_prob(a, t2, q["forms"], zero_ctx(a, shared)))
            ctrl2, ctrlh = [], []
            for _ in range(cf["n_controls"]):
                s = matched_random(a, shared, rng, exclude=shared)
                ctrl2.append(rel_change(P0, answer_prob(a, text, q["forms"], zero_ctx(a, s))))
                ctrlh.append(rel_change(H0, answer_prob(a, t2, q["forms"], zero_ctx(a, s))))
            p95 = float(np.quantile(ctrl2, 0.95))
            r.update(P_twohop=P0, P_hop2=H0, drop_twohop=d2, drop_hop2=dh, ctrl_twohop_p95=p95,
                     ctrl_twohop_median=float(np.median(ctrl2)), ctrl_hop2_median=float(np.median(ctrlh)),
                     ctrl_hop2_p95=float(np.quantile(ctrlh, 0.95)),
                     pass_i=d2 > p95, pass_ii=dh < 0.5 * d2)
        else:
            r.update(pass_i=False, pass_ii=None)
        r["passes"] = bool(r["pass_i"]) and bool(r["pass_ii"])
        brows.append(r)
        log("B3b", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in r.items() if kk != "shared_heads"})
    write_csv(c.out / "b3_loo.csv", brows)
    # (c) shared heads vs part A's broadcast heads
    cnt = {}
    for k in c.pos:
        for s in set(sets[k]):
            cnt[s] = cnt.get(s, 0) + 1
    shared_all = sorted(s for s, m in cnt.items() if m >= cf["shared_min"])
    shared_heads = [s for s in shared_all if s[0] == "head"]
    loo_heads = sorted({parse(h) for r in brows for h in r["shared_heads"].split()})
    bpath = ROOT / "001_broadcast_weights" / "results" / c.model_name / "a2_broadcast.json"
    cres = dict(shared_min=cf["shared_min"], shared_heads=[cname(s) for s in shared_heads],
                shared_neurons=sum(1 for s in shared_all if s[0] == "neuron"),
                loo_shared_heads=[cname(s) for s in loo_heads],
                head_counts={cname(s): m for s, m in sorted(cnt.items()) if s[0] == "head"})
    if bpath.exists():
        sel = json.load(open(bpath))
        for kind, pops in sel.items():
            bh = {("head", l, h) for l, h in pops["J"]["heads"]}
            cres[f"broadcast_{kind}"] = [cname(s) for s in sorted(bh)]
            cres[f"overlap_shared_{kind}"] = [cname(s) for s in sorted(bh & set(shared_heads))]
            cres[f"overlap_loo_{kind}"] = [cname(s) for s in sorted(bh & set(loo_heads))]
            cres[f"overlap_any_carrier_{kind}"] = [cname(s) for s in sorted(bh & {s for k in c.pos for s in sets[k]})]
    # (d) bystanders
    drows = []
    for k in c.bys:
        r = dict(question=k, passes_B2=b2[k]["passes_B2"], in_shared=len(set(sets[k]) & set(shared_all)),
                 heads_in_shared=len({s for s in sets[k] if s[0] == "head"} & set(shared_heads)))
        for p in c.pos:
            obs = jaccard(sets[k], sets[p])
            null = null_jaccard(a, sets[k], sets[p], rng, cf["null_draws"])
            r[f"jaccard_{p}"] = obs
            r[f"null_mean_{p}"] = float(null.mean())
            r[f"p_{p}"] = float((1 + (null >= obs).sum()) / (1 + len(null)))
        drows.append(r)
        log("B3d", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items() if kk.startswith(("jacc", "in_", "pass"))})
    write_csv(c.out / "b3_bystanders.csv", drows)
    # verdict
    n_pos = len(c.pos)
    n_shared = sum(r["passes"] for r in brows)
    n_fail_i = sum(not r["pass_i"] for r in brows)
    own_pass = [str(b2[k]["passes_B2"]) == "True" for k in c.pos]
    if sum(not x for x in own_pass) > n_pos / 2:
        verdict = "attribution didn't find carriers"
    elif n_shared >= 4:
        verdict = "a shared mechanism"
    elif n_fail_i >= 3 and all(own_pass):
        verdict = "separate circuits per bridge"
    else:
        verdict = "no rule met"
    cres.update(verdict=verdict, n_questions_passing_i_and_ii=n_shared, n_failing_i=n_fail_i,
                own_carrier_sets_passing_B2=sum(own_pass))
    json.dump(cres, open(c.out / "b3.json", "w"), indent=1)
    log("B3 verdict", verdict, cres)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--stages", nargs="+", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    c = Ctx(args.model or cfg["model"], args.dtype)
    for s in args.stages:
        log("stage", s)
        r = globals()[f"stage_{s}"](c)
        if s == "b0" and r is False and c.model_name != "gpt2":
            log("STOP: B0 does not reproduce")
            sys.exit(2)
    log("DONE")


if __name__ == "__main__":
    main()
