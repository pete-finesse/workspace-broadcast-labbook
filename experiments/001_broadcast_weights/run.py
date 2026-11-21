"""Experiment 001: the paper's weight measures of broadcast on one model.

  A1   MLP gain, weights only          results/a1.csv
  A1c  MLP gain in context (JVPs)      results/a1c.csv
  A2   OV gain / label preservation    results/a2_heads.csv, results/a2_broadcast.json
  A3   broadcast-head ablation         results/a3.csv
  summary + verdicts                   results/summary.md, results/verdicts.json

  python run.py --model qwen3.5-4b --stages a1 a2 a1c a3 summary
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).parent
POPS_A1 = ["J", "mlp_rows", "random"]
POPS_A2 = ["J", "J_rot", "mlp_rows", "random"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    return dict(median=float(np.median(x)), q25=float(np.quantile(x, 0.25)), q75=float(np.quantile(x, 0.75)))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


class Ctx:
    def __init__(self, model, variant=None):
        from wsb.load import load
        from wsb.measures import random_rotation, random_unit
        self.cfg = cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.model_name = model
        self.samples = json.load(open(HERE / f"samples_{model}.json"))
        self.out = HERE / "results" / model
        if variant:   # post-hoc variant: another J-lens token sample, results in their own folder
            self.samples["token_ids"] = json.load(open(HERE / f"samples_{model}_{variant}.json"))["token_ids"]
            self.out = self.out / f"posthoc_{variant}"
        self.out.mkdir(parents=True, exist_ok=True)
        log("loading", model)
        dt = cfg["dtype"]
        self.arch = load(model, dt[model] if isinstance(dt, dict) else dt)
        a = self.arch
        self.band = list(range(cfg["band"][model][0], cfg["band"][model][1] + 1))
        s0, s1 = cfg["source_layers"][model]
        self.source_layers = list(range(s0, s1 + 1))
        seed, n = cfg["seed"], cfg["populations"]["n"]
        self.R0 = random_unit(n, a.d, seed + 1, a.device)
        self.R1 = random_unit(n, a.d, seed + 2, a.device)
        self.rot = random_rotation(a.d, seed + cfg["populations"]["rotation_seed_offset"], a.device)
        self.tokens = self.samples["token_ids"]
        self.neurons = torch.tensor(self.samples["neuron_ids"], device=a.device)

    def pop(self, name, l):
        from wsb.measures import unit
        a = self.arch
        if name == "J":
            return a.lens_vectors(l, self.tokens)
        if name == "J_rot":
            return a.lens_vectors(l, self.tokens) @ self.rot.T
        if name == "mlp_rows":
            return unit(a.mlp_out_rows(l)[self.neurons])
        if name == "random":
            return self.R1
        raise KeyError(name)

    def passages(self):
        P = self.samples.get("passages")
        if not P:
            sys.exit("no passages in samples file: run prepare.py --text first")
        return P


# ---- A1 ------------------------------------------------------------------------------------------

def stage_a1(c: Ctx):
    from wsb.measures import mlp_out_norms
    rows = []
    for l in c.source_layers:
        mlp = c.arch.mlp(l + 1)
        base = float(mlp_out_norms(mlp, c.R0).median())
        for p in POPS_A1:
            g = (mlp_out_norms(mlp, c.pop(p, l)) / base).cpu().numpy()
            rows.append(dict(layer=l, population=p, **stats(g), mean=float(g.mean())))
        log("A1", l, {r["population"]: round(r["median"], 2) for r in rows[-3:]})
    write_csv(c.out / "a1.csv", rows)


# ---- A1c -----------------------------------------------------------------------------------------

@torch.no_grad()
def mlp_inputs(c: Ctx, layers):
    """Residuals read by the MLPs of `layers` at the sampled passage positions: {l: [N, d]}."""
    from wsb.hooks import capture_mlp_inputs
    a = c.arch
    out = {l: [] for l in layers}
    P = c.passages()
    bs = c.cfg["a3"]["batch"]
    for i in range(0, len(P), bs):
        chunk = P[i:i + bs]
        ids = torch.tensor([p["ids"] for p in chunk], device=a.device)
        st = {}
        with capture_mlp_inputs(a, layers, st):
            a.model(input_ids=ids)
        for l in layers:
            for b, p in enumerate(chunk):
                out[l].append(st[l][b, p["positions"]].float().cpu())
    return {l: torch.cat(v) for l, v in out.items()}


def stage_a1c(c: Ctx):
    from wsb.measures import mlp_jvp_norms
    torch.backends.cuda.matmul.allow_tf32 = bool(c.cfg["a1c"]["matmul_tf32"])
    X = mlp_inputs(c, [l + 1 for l in c.source_layers])
    log("A1c residuals", {l: tuple(v.shape) for l, v in list(X.items())[:1]})
    rows = []
    for l in c.source_layers:
        mlp = c.arch.mlp(l + 1)
        t0 = time.time()
        Xl = X[l + 1].to(c.arch.device)
        base = float(mlp_jvp_norms(mlp, Xl, c.R0).mean(0).median())
        for p in POPS_A1:
            g = (mlp_jvp_norms(mlp, Xl, c.pop(p, l)).mean(0) / base).cpu().numpy()
            rows.append(dict(layer=l, population=p, **stats(g), mean=float(g.mean())))
        log("A1c", l, f"{time.time() - t0:.0f}s", {r["population"]: round(r["median"], 2) for r in rows[-3:]})
        write_csv(c.out / "a1c.csv", rows)
    torch.backends.cuda.matmul.allow_tf32 = False


# ---- A2 ------------------------------------------------------------------------------------------

def stage_a2(c: Ctx):
    from wsb.measures import broadcast_select, head_metrics
    a = c.arch
    rows = []
    lens_layers = set(a.lens.source_layers)
    for l in range(1, a.n_layers):
        if l - 1 not in lens_layers:
            continue
        hg = a.heads(l)
        for p in POPS_A2:
            m = head_metrics(hg, c.pop(p, l - 1), c.R0)
            for h in range(hg.n_heads):
                rows.append(dict(layer=l, head=h, kind=hg.kind, approximate=hg.approximate, population=p,
                                 gain=float(m["gain"][h]), lp=float(m["lp"][h])))
        log("A2", l, hg.kind, {p: round(float(np.median([r["gain"] for r in rows if r["layer"] == l and r["population"] == p])), 2)
                               for p in POPS_A2})
    write_csv(c.out / "a2_heads.csv", rows)
    a2 = c.cfg["a2"]
    sel = {}
    for kind in sorted({r["kind"] for r in rows}):
        for p in POPS_A2:
            pool = [r for r in rows if r["kind"] == kind and r["population"] == p and r["layer"] in c.band]
            if not pool:
                continue
            idx = broadcast_select([r["gain"] for r in pool], [r["lp"] for r in pool], a2["frac"], a2["min_k"])
            sel.setdefault(kind, {})[p] = dict(
                pool_size=len(pool),
                heads=[[pool[i]["layer"], pool[i]["head"]] for i in idx],
                gain=[pool[i]["gain"] for i in idx], lp=[pool[i]["lp"] for i in idx])
    json.dump(sel, open(c.out / "a2_broadcast.json", "w"), indent=1)
    x = a2.get("extra_1pct")
    if x and c.model_name in x["models"]:     # labelled extra: the paper's 1%; never changes a verdict
        sel1 = {}
        for kind in sel:
            for p in POPS_A2:
                pool = [r for r in rows if r["kind"] == kind and r["population"] == p and r["layer"] in c.band]
                idx = broadcast_select([r["gain"] for r in pool], [r["lp"] for r in pool], x["frac"], x["min_k"])
                sel1.setdefault(kind, {})[p] = dict(
                    pool_size=len(pool), heads=[[pool[i]["layer"], pool[i]["head"]] for i in idx],
                    gain=[pool[i]["gain"] for i in idx], lp=[pool[i]["lp"] for i in idx])
        json.dump(sel1, open(c.out / "a2_broadcast_1pct.json", "w"), indent=1)


# ---- A3 ------------------------------------------------------------------------------------------

@torch.no_grad()
def readout_pass(c: Ctx, components):
    """Top-k lens readouts at the sampled positions per band layer, and the top-1 next token at every
    position, with `components` zeroed at every position."""
    from wsb.hooks import capture_residuals, zeroed
    a = c.arch
    k = c.cfg["a3"]["topk"]
    lens_layers = [l for l in c.band if l in a.lens.jacobians]
    P = c.passages()
    bs = c.cfg["a3"]["batch"]
    tops = {l: [] for l in lens_layers}
    top1 = []
    for i in range(0, len(P), bs):
        chunk = P[i:i + bs]
        ids = torch.tensor([p["ids"] for p in chunk], device=a.device)
        st = {}
        with zeroed(a, components), capture_residuals(a, lens_layers, st):
            logits = a.model(input_ids=ids).logits
        top1.append(logits.argmax(-1).flatten())
        del logits
        for l in lens_layers:
            h = torch.cat([st[l][b, p["positions"]] for b, p in enumerate(chunk)])
            tops[l].append(a.lens_logits(h, l).topk(k, dim=-1).indices)
    return {l: torch.cat(v) for l, v in tops.items()}, torch.cat(top1)


def recall(clean, other):
    k = clean.shape[-1]
    return (clean[:, :, None] == other[:, None, :]).any(-1).sum(-1).float().div(k).mean().item()


def stage_a3(c: Ctx):
    run_a3(c, "a2_broadcast.json", "a3.csv")


def stage_a3x(c: Ctx):
    """Labelled extra: A3 with the paper's 1% J broadcast heads."""
    run_a3(c, "a2_broadcast_1pct.json", "a3_1pct.csv")


def run_a3(c: Ctx, sel_file, out_file):
    a = c.arch
    sel = json.load(open(c.out / sel_file))
    pool = "full" if "full" in sel else next(iter(sel))
    bh = [tuple(x) for x in sel[pool]["J"]["heads"]]
    log("A3 broadcast heads", sel_file, bh)
    clean_tops, clean_top1 = readout_pass(c, [])
    rng = random.Random(c.cfg["seed"] + 30)
    by_layer = {}
    for l, h in bh:
        by_layer.setdefault(l, []).append(h)
    sets = [("broadcast", bh)]
    for j in range(c.cfg["a3"]["n_controls"]):
        s = []
        for l, hs in sorted(by_layer.items()):
            _, H, _ = a.head_layout(l)
            s += [(l, h) for h in rng.sample([h for h in range(H) if h not in hs], len(hs))]
        sets.append((f"control_{j}", s))
    rows = []
    for name, s in sets:
        tops, top1 = readout_pass(c, [("head", l, h) for l, h in s])
        changed = (top1 != clean_top1).float().mean().item()
        for l in tops:
            rows.append(dict(set=name, layer=l, recall=recall(clean_tops[l], tops[l]), top1_changed=changed,
                             heads=" ".join(f"L{l}H{h}" for l, h in s)))
        log("A3", name, f"top1 changed {changed:.3f}", "min recall", round(min(r["recall"] for r in rows[-len(tops):]), 3))
        write_csv(c.out / out_file, rows)


# ---- summary ---------------------------------------------------------------------------------------

def read_csv(p):
    return list(csv.DictReader(open(p))) if p.exists() else []


def a3_section(rows, band, title):
    lines, v = [], None
    if not rows:
        return lines, v
    layers = sorted({int(r["layer"]) for r in rows})
    bh = {int(r["layer"]): float(r["recall"]) for r in rows if r["set"] == "broadcast"}
    ctrl = {l: [float(r["recall"]) for r in rows if r["set"] != "broadcast" and int(r["layer"]) == l] for l in layers}
    t1b = next(float(r["top1_changed"]) for r in rows if r["set"] == "broadcast")
    t1c = sorted({(r["set"], float(r["top1_changed"])) for r in rows if r["set"] != "broadcast"})
    lines += [title, "",
              "| layer | recall@25, broadcast | controls median | controls 5th pct | below 5th pct |", "|---|---|---|---|---|"]
    below = []
    for l in layers:
        p5 = float(np.quantile(ctrl[l], 0.05))
        if bh[l] < p5:
            below.append(l)
        if l % 2 == 0 or l in (band[0], band[-1]):
            lines.append(f"| {l} | {bh[l]:.3f} | {np.median(ctrl[l]):.3f} | {p5:.3f} | {'yes' if bh[l] < p5 else ''} |")
    ok = len(below) > 0
    v = dict(replicates=ok, layers_below_p5=below, top1_changed_broadcast=t1b,
                   top1_changed_controls_median=float(np.median([x for _, x in t1c])),
                   min_recall_broadcast=min(bh.values()))
    lines += ["", f"Top-1 next token changed at {t1b:.3f} of positions (controls median "
                  f"{v['top1_changed_controls_median']:.3f}).",
              f"**A3 rule:** below the controls' 5th percentile at {len(below)} band layers "
              f"{below} → **{'replicates' if ok else 'does not replicate'}**.", ""]
    return lines, v


def stage_summary(c: Ctx):
    out, band = c.out, c.band
    v, lines = {}, [f"# Part A on {c.model_name}", "", f"Band (workspace layers): {band[0]}–{band[-1]}.", ""]
    lines += ["## Architecture", "", "```", json.dumps(c.arch.facts(), indent=1, default=str), "```", ""]
    for name, label in [("a1", "A1 · MLP gain, weights only"), ("a1c", "A1c · MLP gain in context")]:
        rows = read_csv(out / f"{name}.csv")
        if not rows:
            continue
        g = {(int(r["layer"]), r["population"]): float(r["median"]) for r in rows}
        layers = sorted({k[0] for k in g})
        lines += [f"## {label}", "", "Median gain (random = 1). Source layer l, MLP of layer l+1.", "",
                  "| layer | in band | J | MLP rows | random |", "|---|---|---|---|---|"]
        for l in layers:
            if l % 2 == 0 or l in (band[0], band[-1]):
                lines.append(f"| {l} | {'yes' if l in band else ''} | {g[(l, 'J')]:.2f} | {g[(l, 'mlp_rows')]:.2f} | {g[(l, 'random')]:.2f} |")
        if name == "a1":
            jb = {l: g[(l, "J")] for l in layers if l in band}
            peak_l = max(jb, key=jb.get)
            rows_max = max(g[(l, "mlp_rows")] for l in layers if l in band)
            ok = jb[peak_l] >= 3 and rows_max <= 1.5
            v["A1"] = dict(replicates=ok, J_band_peak=jb[peak_l], peak_layer=peak_l, mlp_rows_band_max=rows_max)
            lines += ["", f"**A1 rule:** J band peak {jb[peak_l]:.2f} at L{peak_l} (needs ≥ 3); MLP-row gain max in band "
                          f"{rows_max:.2f} (needs ≤ 1.5) → **{'replicates' if ok else 'does not replicate'}**."]
        else:
            jb = {l: g[(l, "J")] for l in layers if l in band}
            peak_l = max(jb, key=jb.get)
            v["A1c"] = dict(J_band_peak=jb[peak_l], peak_layer=peak_l,
                            mlp_rows_band_max=max(g[(l, "mlp_rows")] for l in layers if l in band))
            lines += ["", f"A1c (no rule): J band peak {jb[peak_l]:.2f} at L{peak_l}."]
        lines.append("")
    sp = out / "a2_broadcast.json"
    if sp.exists():
        sel = json.load(open(sp))
        verdict_pool = c.cfg["a2"]["verdict_pool"] if c.cfg["a2"]["verdict_pool"] in sel else next(iter(sel))
        lines += ["## A2 · Broadcast heads", "",
                  "Per pool and population: its broadcast heads (best ceil(5%) by worse rank, ≥ 4), median [IQR] of "
                  "their gain and label preservation on that population.", "",
                  "| pool | population | pool size | heads | gain | label preservation |", "|---|---|---|---|---|---|"]
        for kind, pops in sel.items():
            for p, s in pops.items():
                hs = " ".join(f"L{l}H{h}" for l, h in s["heads"])
                sg, sl = stats(s["gain"]), stats(s["lp"])
                lines.append(f"| {kind}{' (approximate)' if kind == 'linear' else ''} | {p} | {s['pool_size']} | {hs} | "
                             f"{sg['median']:.2f} [{sg['q25']:.2f}, {sg['q75']:.2f}] | "
                             f"{sl['median']:.3f} [{sl['q25']:.3f}, {sl['q75']:.3f}] |")
        for kind, pops in sel.items():
            J = pops["J"]
            checks = {}
            for p in pops:
                if p == "J":
                    continue
                checks[p] = dict(gain=float(np.median(J["gain"])) > float(np.quantile(pops[p]["gain"], 0.75)),
                                 lp=float(np.median(J["lp"])) > float(np.quantile(pops[p]["lp"], 0.75)))
            ok = all(x["gain"] and x["lp"] for x in checks.values())
            v.setdefault("A2_by_pool", {})[kind] = dict(replicates=ok, checks=checks)
            lines += ["", f"A2 rule on the {kind} pool: " + "; ".join(
                f"vs {p}: gain {'above' if x['gain'] else 'not above'}, LP {'above' if x['lp'] else 'not above'}"
                for p, x in checks.items()) + f" → **{'replicates' if ok else 'does not replicate'}**."]
        v["A2"] = dict(replicates=v["A2_by_pool"][verdict_pool]["replicates"], pool=verdict_pool)
        lines += ["", f"**A2 verdict (judged on the {verdict_pool} pool): "
                      f"{'replicates' if v['A2']['replicates'] else 'does not replicate'}.**", ""]
    rows = read_csv(out / "a3.csv")
    a3_lines, a3_v = a3_section(rows, band, "## A3 · Ablating the full-attention broadcast heads")
    lines += a3_lines
    if a3_v:
        v["A3"] = a3_v
    s1 = out / "a2_broadcast_1pct.json"
    if s1.exists():
        sel1 = json.load(open(s1))
        lines += ["## Extra (labelled; no verdict): the paper's 1% broadcast heads", "",
                  "| pool | population | heads | gain | label preservation |", "|---|---|---|---|---|"]
        for kind, pops in sel1.items():
            for p, s_ in pops.items():
                sg, sl = stats(s_["gain"]), stats(s_["lp"])
                lines.append(f"| {kind} | {p} | {' '.join(f'L{l}H{h}' for l, h in s_['heads'])} | "
                             f"{sg['median']:.2f} [{sg['q25']:.2f}, {sg['q75']:.2f}] | "
                             f"{sl['median']:.3f} [{sl['q25']:.3f}, {sl['q75']:.3f}] |")
        for kind, pops in sel1.items():
            J = pops["J"]
            ok = {p: (float(np.median(J["gain"])) > float(np.quantile(pops[p]["gain"], 0.75)),
                      float(np.median(J["lp"])) > float(np.quantile(pops[p]["lp"], 0.75))) for p in pops if p != "J"}
            v.setdefault("extra_1pct", {})[f"A2_{kind}"] = dict(would_replicate=all(g and l for g, l in ok.values()),
                                                                checks={p: dict(gain=g, lp=l) for p, (g, l) in ok.items()})
            lines += ["", f"1% heads, {kind} pool: " + "; ".join(
                f"vs {p}: gain {'above' if g else 'not above'}, LP {'above' if l else 'not above'}" for p, (g, l) in ok.items()), ""]
        l1, v1 = a3_section(read_csv(out / "a3_1pct.csv"), band, "### Extra: A3 with the 1% heads")
        lines += l1
        if v1:
            v["extra_1pct"]["A3"] = v1
    if "A1" in v and "A2" in v:
        v["stop"] = (not v["A1"]["replicates"]) and (not v["A2"]["replicates"])
        lines += [f"**Stop point (A1 and A2 both fail): {'yes' if v['stop'] else 'no'}.**", ""]
    json.dump(v, open(out / "verdicts.json", "w"), indent=1)
    open(out / "summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--stages", nargs="+", default=["a1", "a2", "a1c", "a3", "summary"])
    ap.add_argument("--variant", default=None, help="post-hoc token sample (config: posthoc)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    c = Ctx(args.model or cfg["model"], args.variant)
    for s in args.stages:
        log("stage", s)
        globals()[f"stage_{s}"](c)
    log("DONE")


if __name__ == "__main__":
    main()
