"""Experiment 007: Q3 (forwarding gate), Q1 (replication of experiment 006's S), Q2 (does S care where content comes from?).

  python run.py --reference-kernel --stages q3 q1 q2       (results/<model>/q3.json, q1.json, q2.json; raw_*.pt)
Questions and screening come from q0.json. Directions, transport, patching and nulls are experiment 006's Part B
(part_b.py, imported); prompts and the injection are experiment 005's.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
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
ROOT = HERE.parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(o, p):
    json.dump(o, open(p, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def load_module(path, name):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PB = None


class Ctx:
    def __init__(self, model):
        global PB
        PB = load_module(ROOT / "006_general_channel" / "part_b.py", "part_b006")
        self.PA = load_module(ROOT / "006_general_channel" / "part_a.py", "part_a006")
        self.cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.b = PB.B(model)
        self.R, self.c5, self.a = self.b.R, self.b.c5, self.b.a
        self.dev = self.b.dev
        self.model_name = model
        self.out = HERE / "results" / model
        self.q0 = json.load(open(self.out / "q0.json"))
        r2 = json.load(open(ROOT / "006_general_channel" / "results" / model / "part_b2.json"))
        self.sets = {k: [PB.parse_u(u) for u in v] for k, v in r2["sets"].items()}
        self.S = self.sets["10"]
        if self.dev:
            from importlib import import_module  # noqa: F401
            self.Qdef = load_module(HERE / "q0.py", "q0_007").dev_questions()
        else:
            from wsb.questions23 import NEW
            self.Qdef = NEW
        self.usable = [k for k, v in self.q0.items() if not k.startswith("_") and (v["usable"] or self.dev) and k in self.Qdef]
        w5 = self.c5.words["same_kind"]
        self.pools = dict(country=list(w5.get("colosseum", [])),
                          city=list(dict.fromkeys(w5.get("york", []) + w5.get("mozart", []))))
        self.all_tokens = self.b.tokens["selection"] + self.b.tokens["test"]
        for k in self.usable:
            self.register(k)

    def prompt_of(self, k):
        q, v = self.Qdef[k], self.q0[k]
        cands = q.get("cands", self.R.LETTERS)
        orig = next(cd for cd, forms in cands.items() if q["forms"][0] in forms)
        win = v["window_layers"]
        return self.R.Prompt(self.c5, k, "main", q["user"], q["clue"], win, cands, orig, v["L_read"],
                             v["L_early"] if v["L_early"] is not None else min(win))

    def coef_of(self, d):
        return {int(l): torch.tensor(c, device=self.a.device) for l, c in d.items()}

    def register(self, k):
        q, v = self.Qdef[k], self.q0[k]
        pr = self.prompt_of(k)
        kind = q.get("kind", "country")
        pool = [w for w in self.pools.get(kind, []) if w != q["bridge"][0] and w not in [p for p, _ in v["partners"]]]
        if not pool and self.dev:
            pool = list(self.c5.words["same_kind"].values())[0]
        self.b.register(k, pr, k, q["bridge"][0], [tuple(p) for p in v["partners"]],
                        coef=self.coef_of(v["dose"]["all"]), pool=pool or None)

    def units_in(self, k, S):
        units = self.b.units(self.b.prompt(k)["pr"])
        return [u for u in S if u in units], units

    def fams(self, k):
        """The test-word pairs and unembedding draws (006's seeded test half) and all 50 non-word token pairs."""
        b = self.b
        saved = b.tokens["test"]
        b.tokens["test"] = self.all_tokens
        try:
            fam = b.directions("test", k)
        finally:
            b.tokens["test"] = saved
        return fam


def clusters(f, fam):
    names = f["names"]
    if fam == "unembed":
        return names
    return [n.split("->")[1] for n in names]


# ---- Q3 --------------------------------------------------------------------------------------------

def stage_q3(c):
    rng = random.Random(c.cfg["seed"] + 3)
    out = {}
    for k in c.usable:
        fam = c.fams(k)
        vals = {}
        for name, f in fam.items():
            rows = list(range(len(f["names"])))
            T = c.b.batched(k, f, rows).tolist()
            vals[name] = (T, clusters(f, name))
        st = {name: c.PA.stat(v, cl, 1000, rng) for name, (v, cl) in vals.items()}
        res = {}
        for base in ("unembed", "non_word"):
            ratio = st["out_kind"]["boot"] / st[base]["boot"]
            res[base] = dict(ratio=st["out_kind"]["median"] / st[base]["median"], lo=float(np.quantile(ratio, 0.025)),
                             hi=float(np.quantile(ratio, 0.975)), base_median=st[base]["median"])
        res["medians"] = {n: st[n]["median"] for n in st}
        res["passes"] = bool(res["unembed"]["lo"] > 1)
        out[k] = res
        jdump(out, c.out / "q3.json")
        log("Q3", k, "passes", res["passes"], {b_: round(res[b_]["lo"], 2) for b_ in ("unembed", "non_word")})
    n = sum(v["passes"] for v in out.values())
    out["_verdict"] = dict(passing=n, of=len(c.usable), forwarded=n >= math.ceil(2 * len(c.usable) / 3),
                           passing_questions=[k for k in c.usable if out[k]["passes"]])
    jdump(out, c.out / "q3.json")
    log("Q3 verdict", out["_verdict"])


# ---- Q1 --------------------------------------------------------------------------------------------

def stage_q1(c):
    from wsb.bridges import answer_prob, chat
    from wsb.hooks import component_means, replaced
    from wsb.swap import record
    q3 = json.load(open(c.out / "q3.json"))
    ks = [k for k in c.usable if q3[k]["passes"] or c.dev]
    rng = random.Random(c.cfg["seed"] + 1)
    nnull = 100 if not c.dev else 5
    if c.dev:
        passages = [c.a.tok("The quick brown fox jumps over the lazy dog near the river.", add_special_tokens=False)["input_ids"]] * 2
    else:
        passages = [p["ids"] for p in json.load(open(ROOT / "001_broadcast_weights" / f"samples_{c.model_name}.json"))["passages"]]
    means = component_means(c.a, passages)
    p1 = c.out / "q1.json"
    out = json.load(open(p1)) if p1.exists() else {}
    for k in ks:
        if k in out:
            continue
        t0 = time.time()
        b = c.b
        P = b.prompt(k)
        pr = P["pr"]
        Sn, units = c.units_in(k, c.S)
        fam = c.fams(k)
        f = fam["out_kind"]
        rows = list(range(len(f["names"])))
        nulls = PB.matched_null(Sn, units, rng, nnull)
        curve = {s: [u for u in c.sets[s] if u in units] for s in ("5", "20", "40")}
        T0 = b.batched(k, f, rows)
        vals = b.nec_many(k, f, rows, [Sn] + nulls + list(curve.values()), T0)
        r = dict(n_units=len(Sn), T0_sum=float(T0.sum()), necessity=vals[0])
        nv = vals[1:1 + nnull]
        r.update(null_median=float(np.median(nv)), null_p95=float(np.quantile(nv, 0.95)), null_max=float(np.max(nv)))
        r["curve"] = dict(zip(curve, vals[1 + nnull:]))
        # raw Delta h at the readout tokens: injected, and injected with S restored
        raw = dict(injected=b.run(k, f, rows).half().cpu(), S_restored=b.run(k, f, rows, patch=Sn).half().cpu())
        torch.save(raw, c.out / f"raw_q1_{k}.pt")
        # sufficiency
        suff = []
        for i in range(0, len(rows), 32):
            rr = rows[i:i + 32]
            dH, cap = b.run(k, f, rr, capture=sorted({u[1] for u in Sn}))
            Tinj = b.transport(f, dH, rr)
            srcs = [dict(Z={l: cap[l][j] for l in cap}, N={}, M={}) for j in range(len(rr))]
            f0 = dict(f, U={l: f["U"][l] * 0 for l in pr.window})
            suff.append((b.transport(f, b.run(k, f0, rr, patch=Sn, sources=srcs), rr), Tinj))
        r["sufficiency"] = float(sum(x.sum() for x, _ in suff) / sum(y.sum() for _, y in suff))
        # non-word transport (all 50 pairs)
        g = fam["non_word"]
        r["nonword_necessity"], Tn = b.necessity(k, g, list(range(len(g["names"]))), Sn)
        r["nonword_T0_sum"] = float(Tn.sum())
        # real bridges (counted where need >= 0.5)
        r["need"] = c.q0[k]["need"]
        r["bridge"] = PB.bridge_necessity(b, k, Sn, nulls)
        # clean answers: S and 20 matched sets mean-ablated over WikiText, main and bridge-free prompts
        cl = {}
        ctl = PB.matched_null(Sn, units, rng, 20)
        texts = dict(main=(pr.text, pr.cands[pr.orig]))
        v0 = c.q0[k]
        if v0.get("bf_kept"):
            texts["bridge_free"] = (chat(c.a.tok, v0["bridge_free"]), c.R.LETTERS[v0["bf_answer"]] if not c.dev else [v0["bf_answer"]])
        for nm, (text, forms) in texts.items():
            p0 = answer_prob(c.a, text, forms)
            def dl(s):
                comps = [("head", l, h) for _, l, h in s]
                p1_ = answer_prob(c.a, text, forms, lambda n: replaced(c.a, comps, means, list(range(n))))
                return math.log(max(p1_, 1e-12)) - math.log(max(p0, 1e-12))
            nul = [dl(s) for s in ctl]
            cl[nm] = dict(dlogP=dl(Sn), null_median=float(np.median(nul)), null_p05=float(np.quantile(nul, 0.05)),
                          null_min=float(np.min(nul)))
        r["clean"] = cl
        # attention from the readout tokens, for S's softmax heads (forward only)
        impl = c.a.model.config._attn_implementation
        c.a.model.set_attn_implementation("eager")                 # weights are returned only in eager mode
        try:
            A = record(c.a, pr.P, attn=True)
        finally:
            c.a.model.set_attn_implementation(impl)
        src = sources(c, k)
        att = {}
        for kind, l, h in Sn:
            if kind != "softmax":
                continue
            W = A["A"][l][h][pr.readout]                               # [3, T]
            att[PB.ukey((kind, l, h))] = dict(clue=float(W[:, pr.clue].sum(-1).mean()),
                                              **{s: float(W[:, p].mean()) for s, p in src.items()})
        r["attention"] = att
        r["seconds"] = time.time() - t0
        out[k] = r
        jdump(out, p1)
        log("Q1", k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()
                      if kk in ("n_units", "necessity", "null_p95", "sufficiency", "nonword_necessity", "need", "seconds")},
            "bridge", round(r["bridge"]["necessity"], 3))
    verdict_q1(c, out)


def group(k):
    return "landmark" if k.startswith("V_LM") else "person" if k.startswith("V_LP") else "university" if k.startswith("V_LU") else "dev"


def verdict_q1(c, out):
    ks = [k for k in out if not k.startswith("_")]
    ok = lambda k, t: out[k]["necessity"] >= t and out[k]["necessity"] > out[k]["null_p95"]  # noqa: E731
    pu = [k for k in ks if group(k) in ("person", "university")]
    def holds(t):
        return (sum(ok(k, t) for k in ks) >= math.ceil(2 * len(ks) / 3) and
                (not pu or sum(ok(k, t) for k in pu) >= math.ceil(len(pu) / 2)))
    inside = sum(out[k]["necessity"] <= out[k]["null_max"] for k in ks)
    label = ("replicates" if holds(0.5) else "replicates partly" if holds(0.2) else
             "does not replicate" if inside >= math.ceil(len(ks) / 2) else "mixed")
    nb = [k for k in ks if (out[k]["need"] or 0) >= 0.5]
    cb = sum(out[k]["bridge"]["necessity"] >= 0.3 and out[k]["bridge"]["necessity"] > out[k]["bridge"]["null_p95"] for k in nb)
    by = {g: dict(n=sum(group(k) == g for k in ks), pass_05=sum(ok(k, 0.5) for k in ks if group(k) == g))
          for g in ("landmark", "person", "university", "dev")}
    out["_verdict"] = dict(label=label, n=len(ks), pass_05=sum(ok(k, 0.5) for k in ks), pass_02=sum(ok(k, 0.2) for k in ks),
                           inside_null=inside, by_group=by, bridge_questions=len(nb), carries_bridges_n=cb,
                           carries_bridges=bool(nb) and cb >= math.ceil(2 * len(nb) / 3),
                           replicating=[k for k in ks if ok(k, 0.5)])
    jdump(out, c.out / "q1.json")
    log("Q1 verdict", out["_verdict"])


# ---- Q2 --------------------------------------------------------------------------------------------

def sources(c, k):
    """C1 = the clue's last token; W = 'where'; M = 'name' (first occurrence in the question); E = the question's '?'."""
    P = c.b.prompt(k)["pr"].P
    pr = c.b.prompt(k)["pr"]
    def first(phrase):
        try:
            return P.positions_of(phrase, last=False)[-1]
        except ValueError:
            return None
    out = dict(C1=pr.clue[-1], W=first(" where"), M=first(" name"), E=first("?"))
    return {s: p for s, p in out.items() if p is not None}


def stage_q2(c):
    q1 = json.load(open(c.out / "q1.json"))
    ks = q1["_verdict"]["replicating"] if not c.dev else [k for k in q1 if not k.startswith("_")]
    rng = random.Random(c.cfg["seed"] + 2)
    nnull = 20 if not c.dev else 3
    out = {}
    for k in ks:
        t0 = time.time()
        b = c.b
        P = b.prompt(k)
        pr = P["pr"]
        Sn, units = c.units_in(k, c.S)
        last = c.coef_of(c.q0[k]["dose"]["last"])
        src = sources(c, k)
        res = {}
        nulls = PB.matched_null(Sn, units, rng, nnull)
        raw = {}
        for s, pos in src.items():
            name = f"{k}|{s}"
            prs = copy.copy(pr)
            prs.clue = [pos]
            b.register(name, prs, k, P["bridge"], P["parts"], coef=last, pool=P.get("pool"))
            b.prompts[name]["A"], b.prompts[name]["hA"] = b.clean(k)
            f = b.directions("test", name)["out_kind"]
            rows = list(range(len(f["names"])))
            T0 = b.batched(name, f, rows)
            vals = b.nec_many(name, f, rows, [Sn] + nulls, T0)
            nv = vals[1:]
            res[s] = dict(position=pos, T_sum=float(T0.sum()), necessity=vals[0], null_median=float(np.median(nv)),
                          null_p95=float(np.quantile(nv, 0.95)))
            raw[s] = b.run(name, f, rows).half().cpu()
        torch.save(raw, c.out / f"raw_q2_{k}.pt")
        ref = res["C1"]
        for s, v in res.items():
            v["T_ratio"] = v["T_sum"] / ref["T_sum"] if ref["T_sum"] else float("nan")
            v["no_transport"] = v["T_ratio"] < 0.1
            v["share"] = v["necessity"] / ref["necessity"] if ref["necessity"] else float("nan")
        res["seconds"] = time.time() - t0
        out[k] = res
        jdump(out, c.out / "q2.json")
        log("Q2", k, {s: (round(v["T_ratio"], 2), round(v["necessity"], 2)) for s, v in res.items() if isinstance(v, dict)})
    ks_ = [k for k in out]
    n = len(ks_)
    t3 = math.ceil(2 * n / 3)
    def has(k, s):
        return s in out[k]
    more = sum(all(has(k, s) and out[k][s]["T_ratio"] < 0.5 for s in ("W", "M")) for k in ks_)
    alike = sum(all(has(k, s) and out[k][s]["T_ratio"] >= 0.7 for s in ("W", "M")) for k in ks_)
    amount = "the clue receives more" if more >= t3 else "sources receive alike" if alike >= t3 else "mixed"
    usable = [k for k in ks_ if all(has(k, s) and not out[k][s]["no_transport"] for s in ("W", "M"))]
    gen = sum(all(out[k][s]["share"] >= 0.7 for s in ("W", "M")) for k in usable)
    pref = sum(all(out[k][s]["share"] < 0.5 for s in ("W", "M")) for k in usable)
    t3u = math.ceil(2 * len(usable) / 3) if usable else 1
    share = "source-general" if usable and gen >= t3u else "clue-preferring" if usable and pref >= t3u else "mixed"
    out["_verdict"] = dict(n=n, amount=amount, clue_more=more, alike=alike, share=share, share_questions=len(usable),
                           source_general=gen, clue_preferring=pref)
    jdump(out, c.out / "q2.json")
    log("Q2 verdict", out["_verdict"])


# ---- Q4 (descriptive) ------------------------------------------------------------------------------

def stage_q4(c):
    """Each usable question's own top 10 by exact necessity (006's B1 ranking: attribution, then exact on every
    softmax head, the top 64 gated-delta heads and 32 random ones), and its overlap with S against 006's null."""
    rng = random.Random(c.cfg["seed"] + 4)
    p4 = c.out / "q4.json"
    out = json.load(open(p4)) if p4.exists() else {}
    Sk = {PB.ukey(u) for u in c.S}
    for k in c.usable:
        if k in out:
            continue
        t0 = time.time()
        r = PB.rank_prompt(c.b, k, "selection", rng)
        top = sorted(r["nec"], key=lambda u: -r["nec"][u])[:10]
        units = [PB.ukey(u) for u in c.b.units(c.b.prompt(k)["pr"])]
        by = {}
        for u in units:
            by.setdefault((u[0], PB.parse_u(u)[1]), []).append(u)
        jac = lambda x, y: len(set(x) & set(y)) / len(set(x) | set(y))  # noqa: E731
        obs = jac(top, Sk)
        null = [jac([rng.choice(by[(u[0], PB.parse_u(u)[1])]) for u in top], Sk) for _ in range(1000)]
        out[k] = dict(top10=top, top10_necessity=[r["nec"][u] for u in top], jaccard_with_S=obs,
                      null_p95=float(np.quantile(null, 0.95)), shared_with_S=sorted(set(top) & Sk),
                      best_random_linear=r["recall"]["best_random"], seconds=time.time() - t0)
        jdump(out, p4)
        log("Q4", k, round(obs, 2), round(out[k]["null_p95"], 2), top[:5])


def main():
    if "--reference-kernel" in sys.argv:
        sys.modules["fla"] = None
        sys.argv.remove("--reference-kernel")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--stages", nargs="+", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    c = Ctx(args.model or cfg["model"])
    for s in args.stages:
        t0 = time.time()
        log("stage", s)
        globals()[f"stage_{s}"](c)
        log("stage", s, f"done in {time.time() - t0:.0f}s")
    log("DONE")


if __name__ == "__main__":
    main()
