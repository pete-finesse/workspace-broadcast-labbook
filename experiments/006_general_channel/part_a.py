"""Experiment 006, Part A: when a word's direction is injected at the clue, does that word arrive at the readout tokens?

Rebuilds experiment 005's directions with 005's own code, seeds and draw order (its run.py is imported), reruns the
swaps to recover their signed per-position coefficients, reproduces every value@L in 005's run tables from the saved
raw Delta h, then measures content specificity, adds two fairer random baselines, and applies the gate.

  python part_a.py --reference-kernel            (results/<model>/part_a.json, part_a_<prompt>.csv, tables_a.md)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_005():
    spec = importlib.util.spec_from_file_location("run005", ROOT / "005_forwarding_controls" / "run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---- rebuild 005's prompts and directions -----------------------------------------------------------

def rebuild_specs(R, c5):
    """The prompts of 005 with their setup replayed in 005's order: (tag, stage, key, builder)."""
    cf = c5.cfg
    out = []
    for qi, k in enumerate(c5.qs):
        def b(k=k, qi=qi):
            q = c5.Q[k]
            pr = c5.main_prompt(k)
            rng = random.Random(cf["seed"] + 13 * qi)
            gen = torch.Generator().manual_seed(cf["seed"] + 13 * qi)
            onm = R.on_manifold_pairs(c5, cf["n_per_family"], rng)
            parts = R.expected_for(c5, k, q["cands"], q["hop2"], cf["partners"][k])
            return pr, parts, q["bridge"][0], rng, gen, onm
        out.append((k, "v1", k, b))
    keys = [k for k in (["colosseum", "mozart", "york"] if not c5.dev else c5.qs) if k in c5.qs]
    for qi, k in enumerate(keys):
        def b(k=k, qi=qi):
            q = c5.Q[k]
            pr_main = c5.main_prompt(k)
            bf = dict(text=cf["bridge_free"]["york_screen"]["text"], clue=cf["bridge_free"]["york_screen"]["clue"]) \
                if k == "york" else cf["bridge_free"][k]
            cands = R.LETTERS if not c5.dev else {w: [w] for w in [" P", " T", " E", " C", " F", " I", " R"]}
            orig, _ = R.top_answer(c5, cands, bf["text"])
            pr = R.side_prompt(c5, k, "bridge_free", bf["text"], bf["clue"], cands, orig, pr_main)
            rng = random.Random(cf["seed"] + 101 + qi)
            gen = torch.Generator().manual_seed(cf["seed"] + 101 + qi)
            onm = R.on_manifold_pairs(c5, cf["n_per_family"], rng)
            return pr, [(w, orig) for w in cf["partners"][k]], q["bridge"][0], rng, gen, onm
        out.append((f"{k}_bridge_free", "v2", k, b))
    k3 = "york" if not c5.dev else c5.qs[0]
    for qi, (name, spec) in enumerate(cf["york_questions"].items()):
        if not isinstance(spec, dict):
            continue

        def b(name=name, spec=spec, qi=qi):
            q = c5.Q[k3]
            pr_main = c5.main_prompt(k3)
            cands = {w: [w] for w in spec["answers"]}
            orig, _ = R.top_answer(c5, cands, spec["text"])
            pr = R.side_prompt(c5, k3, name, spec["text"], cf["clue"][k3], cands, orig, pr_main)
            parts = R.expected_for(c5, k3, cands, spec["hop2"], cf["partners"][k3])
            rng = random.Random(cf["seed"] + 201 + qi)
            gen = torch.Generator().manual_seed(cf["seed"] + 201 + qi)
            onm = R.on_manifold_pairs(c5, cf["n_per_family"], rng)
            return pr, parts, q["bridge"][0], rng, gen, onm
        out.append((f"{k3}_{name}", "v3", k3, b))
    return out


@torch.no_grad()
def rerun_swaps(R, c5, pr, parts, bridge):
    """005's swap runs again, keeping the signed per-position coefficient c(l, p) |b - a|(l) and the edit's directions."""
    a = c5.arch
    t_orig = pr.first_tok(pr.orig)
    HA, _, _ = R.run_rows(c5, pr, 1, ExitStack(), t_orig, t_orig)
    out = []
    for w, exp in parts:
        a_dirs = {l: R.unit(R.lens_mean(c5, bridge, l)) for l in pr.window}
        b_dirs = {l: R.unit(R.lens_mean(c5, w, l)) for l in pr.window}
        store = {}
        HB, _, _ = R.run_rows(c5, pr, 1, R.swap_hooks(a, pr.window, pr.clue, a_dirs, b_dirs, store), pr.first_tok(exp), t_orig)
        nba = {l: float((b_dirs[l] - a_dirs[l]).norm()) for l in pr.window}
        coef = {l: store[l] * nba[l] for l in pr.window}
        dose = float(np.mean([float(coef[l].abs().mean()) for l in pr.window]))
        move = {l: R.unit(b_dirs[l] - a_dirs[l]) for l in pr.window}
        out.append(dict(partner=w, expected=exp, coef=coef, dose=dose, move=move, dH=(HB - HA)[0]))
    return HA, out


def inj_coef(coef, u, that, window):
    """Mean over window layers and clue positions of c(l, p) |b - a| <u(l), t_hat(l)> (signed)."""
    vals = []
    for l in window:
        dot = (u[l] * that[l]).sum(-1)                           # [R] or scalar
        vals.append(coef[l].mean() * dot)
    return torch.stack(vals).mean(0)


# ---- Part A -----------------------------------------------------------------------------------------

def resolve_nonword(c5, cfg):
    tok = c5.arch.tok
    keep = []
    for s in cfg["non_word_tokens"]["candidates"]:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and ids[0] not in keep:
            keep.append(ids[0])
        if len(keep) == cfg["non_word_tokens"]["n"]:
            break
    return keep


def unembed_moments(c5):
    W = c5.arch.W_U.float() * c5.arch.g_final[None]
    mu = W.mean(0)
    X = W - mu
    S = X.T @ X / (W.shape[0] - 1)
    L = torch.linalg.cholesky(S + 1e-6 * torch.eye(S.shape[0], device=S.device) * S.diagonal().mean())
    return mu, L


def boot_median(vals, clusters, n, rng):
    by = {}
    for v, cl in zip(vals, clusters):
        by.setdefault(cl, []).append(v)
    keys = list(by)
    out = []
    for _ in range(n):
        s = [x for k in (keys[rng.randrange(len(keys))] for _ in keys) for x in by[k]]
        out.append(float(np.median(s)))
    return np.array(out)


def stat(vals, clusters, n, rng):
    b = boot_median(vals, clusters, n, rng)
    return dict(median=float(np.median(vals)), lo=float(np.quantile(b, 0.025)), hi=float(np.quantile(b, 0.975)), boot=b)


def main():
    if "--reference-kernel" in sys.argv:
        sys.modules["fla"] = None
        sys.argv.remove("--reference-kernel")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    R = load_005()
    model = args.model or cfg["model"]
    c5 = R.Ctx(model)
    c5.words = json.load(open(ROOT / "005_forwarding_controls" / "results" / model / "words_resolved.json"))
    out_dir = HERE / "results" / model
    out_dir.mkdir(parents=True, exist_ok=True)
    a = c5.arch
    res5 = ROOT / "005_forwarding_controls" / "results" / model
    nonword = resolve_nonword(c5, cfg)
    mu, Lc = unembed_moments(c5)
    brng = random.Random(cfg["seed"])
    nb = cfg["part_a"]["bootstrap"]["n"]
    summary = dict(nonword_tokens=[a.tok.decode([t]) for t in nonword], prompts={}, reproduction={})
    for pi, (tag, stage, k, builder) in enumerate(rebuild_specs(R, c5)):
        t0 = time.time()
        pr, parts, bridge, rng, gen, onm = builder()
        HA, swaps = rerun_swaps(R, c5, pr, parts, bridge)
        fams = {f: R.family_dirs(c5, pr, pr.key, f, rng, gen, onm) for f in R.FAMILIES}
        raw = torch.load(res5 / f"raw_{stage}_{k if stage != 'v3' else tag.split('_', 1)[1]}.pt")
        csv_name = f"{stage}_runs_{k if stage != 'v3' else tag.split('_', 1)[1]}.csv"
        csv_rows = list(csv.DictReader(open(res5 / csv_name)))
        Ls = [pr.L_read, pr.L_early]
        # new baselines: unembedding-matched lens directions and non-word tokens
        g2 = torch.Generator().manual_seed(cfg["seed"] + 1000 + pi)
        Z = torch.randn(50, a.d, generator=g2).to(a.device) @ Lc.T          # zero mean, the vocabulary's covariance
        prng = random.Random(cfg["seed"] + 2000 + pi)
        tpairs = [(x, y) for x in nonword for y in nonword if x != y]
        prng.shuffle(tpairs)
        tpairs = tpairs[:50]
        tv = {l: a.lens_vectors(l, nonword) for l in sorted(set(pr.window) | set(Ls))}   # [n_tok, d] unit
        ti = {tk: i for i, tk in enumerate(nonword)}
        newf = {
            "unembed_matched": [dict(name=f"uz{j}", u={l: R.unit(Z[j] @ a.J(l)) for l in pr.window},
                                     t={L: R.unit(Z[j] @ a.J(L)) for L in Ls}, s=None) for j in range(50)],
            "non_word": [dict(name=f"{x}->{y}", u={l: R.unit(tv[l][ti[y]] - tv[l][ti[x]]) for l in pr.window},
                              t={L: tv[L][ti[y]] for L in Ls}, s=None, pair=(x, y)) for x, y in tpairs]}
        rows, rep = [], []
        for si, sw in enumerate(swaps):
            Q = {L: R.answer_basis(c5, pr, sw["expected"], L) for L in Ls}
            # swap: reproduce, specificity
            for L in Ls:
                dH = sw["dH"][pr.layers.index(L)]                   # [3, d]
                raw_sw = raw["swaps"][sw["partner"]].get(L)
                t = R.perp(R.lens_dir(c5, sw["partner"], L)[None], Q[L])[0]
                val = float((dH * t).sum(-1).mean())
                ref = [float(r[f"value@{L}"]) for r in csv_rows if r["family"] == "swap" and r["swap"] == sw["partner"]][0]
                rep.append(dict(prompt=tag, family="swap", swap=sw["partner"], layer=L, value=val, csv=ref,
                                from_raw=float((raw_sw.float().to(a.device) * t).sum(-1).mean()) if raw_sw is not None else None))
                others = [float((dH * R.perp(R.lens_dir(c5, w, L)[None], Q[L])[0]).sum(-1).mean()) for w in c5.words["same_kind"][k]]
                inj = float(inj_coef(sw["coef"], sw["move"], {l: R.lens_dir(c5, sw["partner"], l) for l in pr.window}, pr.window))
                nrm = float(dH.norm(dim=-1).mean())
                rows.append(dict(prompt=tag, swap=sw["partner"], family="swap", direction=f"{bridge}->{sw['partner']}",
                                 cluster=sw["partner"], layer=L, value=val, spec=val - float(np.median(others)), inj=inj,
                                 spec_per_coef=(val - float(np.median(others))) / inj, norm_per_dose=nrm / sw["dose"],
                                 share=val / nrm))
            # controls from the saved raw Delta h, and the two new baselines run now
            for f, dirs in list(fams.items()) + list(newf.items()):
                U = {l: torch.stack([x["u"][l] for x in dirs]) for l in pr.window}
                if f in fams:
                    chunks = raw["controls"][f][sw["partner"]]
                    dHs = {L: torch.cat([ch[L] for ch in chunks]).float().to(a.device) for L in Ls}   # [50, 3, d]
                else:
                    t_orig = pr.first_tok(pr.orig)
                    H, _, _ = R.run_rows(c5, pr, len(dirs), R.inject_hooks(a, pr.window, pr.clue, sw["coef"], U),
                                         t_orig, t_orig)
                    dHs = {L: (H - HA)[:, pr.layers.index(L)] for L in Ls}
                that = {l: (torch.stack([R.lens_dir(c5, x["name"].split("->")[1], l) for x in dirs])
                            if f in ("same_kind", "out_kind") else
                            torch.stack([tv[l][ti[x["pair"][1]]] for x in dirs]) if f == "non_word" else U[l])
                        for l in pr.window}
                inj = inj_coef(sw["coef"], U, that, pr.window)               # [50]
                ref = [r for r in csv_rows if r["family"] == f and r["swap"] == sw["partner"]]
                for L in Ls:
                    dH = dHs[L]
                    T = R.perp(torch.stack([x["t"][L] for x in dirs]), Q[L])         # [50, d]
                    if f in ("same_kind", "out_kind"):
                        pool = c5.words[f][k]
                        P = R.perp(torch.stack([R.lens_dir(c5, w, L) for w in pool]), Q[L])
                        M = torch.einsum("rpd,wd->rw", dH, P) / dH.shape[1]           # [50, pool]
                        idx = {w: i for i, w in enumerate(pool)}
                    elif f == "non_word":
                        P = R.perp(tv[L], Q[L])
                        M = torch.einsum("rpd,wd->rw", dH, P) / dH.shape[1]           # [50, n_tok]
                    else:
                        M = torch.einsum("rpd,wd->rw", dH, T) / dH.shape[1]           # [50, 50]
                    vals = (dH * T[:, None]).sum(-1).mean(-1)
                    nrm = dH.norm(dim=-1).mean(-1)
                    for j, x in enumerate(dirs):
                        if f in ("same_kind", "out_kind"):
                            src, tgt = x["name"].split("->")
                            oth = [float(M[j, idx[w]]) for w in pool if w not in (src, tgt)]
                            cl = tgt
                        elif f == "non_word":
                            xs, ys = x["pair"]
                            oth = [float(M[j, ti[tk]]) for tk in nonword if tk not in (xs, ys)]
                            cl = str(ys)
                        else:
                            oth = [float(M[j, i]) for i in range(len(dirs)) if i != j]
                            cl = x["name"]
                        v = float(vals[j])
                        sp = v - float(np.median(oth))
                        rows.append(dict(prompt=tag, swap=sw["partner"], family=f, direction=x["name"], cluster=cl, layer=L,
                                         value=v, spec=sp, inj=float(inj[j]), spec_per_coef=sp / float(inj[j]),
                                         norm_per_dose=float(nrm[j]) / sw["dose"], share=v / float(nrm[j])))
                        if f in fams:
                            rep.append(dict(prompt=tag, family=f, swap=sw["partner"], layer=L, direction=x["name"],
                                            value=v, csv=float(ref[j][f"value@{L}"]), csv_direction=ref[j]["direction"]))
        write_csv(out_dir / f"part_a_{tag}.csv", rows)
        diffs = [abs(r["value"] - r["csv"]) for r in rep]
        rels = [abs(r["value"] - r["csv"]) / max(abs(r["csv"]), 1e-6) for r in rep]
        names_ok = all(r.get("csv_direction", r.get("direction")) == r.get("direction") for r in rep if "direction" in r)
        summary["reproduction"][tag] = dict(n=len(rep), max_abs=max(diffs), max_rel=max(rels), names_match=names_ok,
                                            swap_raw_max_abs=max(abs(r["value"] - r["from_raw"]) for r in rep
                                                                 if r["family"] == "swap" and r["from_raw"] is not None))
        # per-family statistics with clustered bootstrap
        ps = {}
        for L in Ls:
            sl = {}
            for f in ["swap"] + R.FAMILIES + list(newf):
                rr = [r for r in rows if r["family"] == f and r["layer"] == L]
                if not rr:
                    continue
                sl[f] = {m: stat([r[m] for r in rr], [r["cluster"] for r in rr], nb, brng)
                         for m in ("norm_per_dose", "share", "spec_per_coef")}
            ps[str(L)] = sl
        g = {}
        sl = ps[str(pr.L_read)]
        for base in ("unembed_matched", "non_word", "random_lens", "on_manifold"):
            ratio = sl["out_kind"]["spec_per_coef"]["boot"] / sl[base]["spec_per_coef"]["boot"]
            g[base] = dict(ratio=sl["out_kind"]["spec_per_coef"]["median"] / sl[base]["spec_per_coef"]["median"],
                           lo=float(np.quantile(ratio, 0.025)), hi=float(np.quantile(ratio, 0.975)),
                           base_median=sl[base]["spec_per_coef"]["median"])
        g["passes"] = bool(g["unembed_matched"]["lo"] > 1 and g["non_word"]["lo"] > 1)
        boost = {str(L): ps[str(L)]["same_kind"]["spec_per_coef"]["median"] / ps[str(L)]["out_kind"]["spec_per_coef"]["median"]
                 for L in Ls}
        summary["prompts"][tag] = dict(
            stage=stage, layers=dict(L_read=pr.L_read, L_early=pr.L_early), gate=g, same_over_out_kind=boost,
            stats={L: {f: {m: {kk: vv for kk, vv in s.items() if kk != "boot"} for m, s in d.items()} for f, d in sl_.items()}
                   for L, sl_ in ps.items()}, seconds=time.time() - t0)
        json.dump(summary, open(out_dir / "part_a.json", "w"), indent=1)
        log("A", tag, "repro max abs", round(max(diffs), 6), "gate", g["passes"],
            {b: round(g[b]["lo"], 2) for b in ("unembed_matched", "non_word")}, f"{time.time() - t0:.0f}s")
    main_ = [t for t, v in summary["prompts"].items() if v["stage"] == "v1"]
    bf = [t for t, v in summary["prompts"].items() if v["stage"] == "v2"]
    nm, nb_ = sum(summary["prompts"][t]["gate"]["passes"] for t in main_), sum(summary["prompts"][t]["gate"]["passes"] for t in bf)
    need_m, need_b = (4, 2) if not c5.dev else (0, 0)
    summary["gate"] = dict(main_passing=nm, of_main=len(main_), bridge_free_passing=nb_, of_bridge_free=len(bf),
                           passes=nm >= need_m and nb_ >= need_b)
    json.dump(summary, open(out_dir / "part_a.json", "w"), indent=1)
    log("GATE", summary["gate"])


if __name__ == "__main__":
    main()
