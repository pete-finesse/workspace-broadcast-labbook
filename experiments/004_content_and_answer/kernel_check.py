"""Agreement check before a kernel or GPU change: 4 of experiment 003's S1 swaps (set d, window mode) rerun here,
flips compared with 003's saved values, and the time of 256 patched rows.

  python kernel_check.py --tag reference     (writes results/<model>/kernel_check_<tag>.json)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

SWAPS = [("spider", "bee"), ("hockey", "golf"), ("york", "Montreal"), ("colosseum", "Germany")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    import run as R
    c = R.Ctx("qwen3.5-4b")
    try:
        import fla  # noqa: F401
        kernel = "flash-linear-attention"
    except ImportError:
        kernel = "reference (torch)"
    ref = {(r["question"], r["partner"]): float(r["flip"]) for r in
           csv.DictReader(open(HERE.parent / "003_swap_tracing" / "results" / "qwen3.5-4b" / "s1.csv")) if r["set"] == "d"}
    pj = {}
    rows = []
    for k, w in SWAPS:
        t = c.task(k)
        exp = R.top_answer(c, t.cands, t.hop2.format(w))[0]
        s = R.Swap(c, t, w, exp, "d", attn=False)
        rows.append(dict(question=k, partner=w, expected=exp, flip=s.flip, flip_003=ref[(k, w)],
                         rel_diff=abs(s.flip - ref[(k, w)]) / abs(ref[(k, w)])))
        print(rows[-1], flush=True)
    # timing: 256 single-head patches on one arm-c swap
    t = c.task("colosseum")
    s = R.Swap(c, t, "Germany", "G", "c", attn=False)
    items = [[("head", l, h, t.readout[-1])] for l in range(10, 26) for h in range(16)][:256]
    torch.cuda.synchronize()
    t0 = time.time()
    s.run(c, items, "suff")
    torch.cuda.synchronize()
    dt = time.time() - t0
    out = dict(kernel=kernel, gpu=torch.cuda.get_device_name(0), swaps=rows, max_rel_diff=max(r["rel_diff"] for r in rows),
               seconds_256_rows=dt, ms_per_row=1000 * dt / 256)
    print(out, flush=True)
    json.dump(out, open(c.out / f"kernel_check_{args.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
