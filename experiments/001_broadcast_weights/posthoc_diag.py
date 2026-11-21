"""Post-hoc diagnostic (added after A1 failed; changes no verdict): could the weights-only MLP gain of
J-lens vectors be low for a reason that is about the population rather than broadcast?

Per source layer l, on the same 2000 J-lens vectors as A1:
  mean_cos          mean pairwise cosine of the J vectors (anisotropy)
  mean_dir_share    mean squared cosine of a J vector with the population's mean direction
  gain_mean_dir     A1 gain of the mean direction itself
  gain_J            A1 median gain (as in A1)
  gain_J_centred    A1 median gain after projecting the mean direction out of each vector
  gain_weight_J     share of J vectors' energy, weighted by the next MLP's pre-norm gain^2, relative to random
  eps_vs_1_over_d   the pre-norm's eps divided by 1/d (eps matters for a unit vector only if this is not small)

  python posthoc_diag.py --model qwen3.5-4b --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from wsb.arch import norm_gain
    from wsb.load import load
    from wsb.measures import _rms_eps, mlp_out_norms, random_unit, unit
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    s = json.load(open(HERE / f"samples_{args.model}.json"))
    a = load(args.model, "float32", args.device)
    R0 = random_unit(cfg["populations"]["n"], a.d, cfg["seed"] + 1, a.device)
    rows = []
    s0, s1 = cfg["source_layers"][args.model]
    for l in range(s0, s1 + 1, 2):
        V = a.lens_vectors(l, s["token_ids"])
        mlp = a.mlp(l + 1)
        base = float(mlp_out_norms(mlp, R0).median())
        m = unit(V.mean(0, keepdim=True))
        Vc = unit(V - (V @ m.T) * m)
        g2 = norm_gain(mlp.norm) ** 2
        n = len(V)
        rows.append(dict(
            layer=l,
            mean_cos=float(((V @ V.T).sum() - n) / (n * (n - 1))),
            mean_dir_share=float(((V @ m.T) ** 2).mean()),
            gain_mean_dir=float(mlp_out_norms(mlp, m)[0] / base),
            gain_J=float((mlp_out_norms(mlp, V) / base).median()),
            gain_J_centred=float((mlp_out_norms(mlp, Vc) / base).median()),
            gain_weight_J=float(((V ** 2) @ g2).mean() / ((R0 ** 2) @ g2).mean()),
            eps_vs_1_over_d=_rms_eps(mlp.norm) * a.d))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    out = HERE / "results" / args.model / "posthoc_diag.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
