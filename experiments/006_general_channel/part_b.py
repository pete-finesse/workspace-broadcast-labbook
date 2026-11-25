"""Experiment 006, Part B: a shared set of attention units carrying content-specific forwarding?

Selection and test halves share no bridge and no word. Units are attention heads (softmax heads, and each gated-delta
head) in the layers from the first window layer to L_read - 1. Necessity of a set = the share of the transport
target lost when the set's outputs at the three readout tokens are patched back to the un-injected run's values.

  python part_b.py --reference-kernel --stages b0 b1 b2 b3 b4      (results/<model>/part_b*.json, *.csv)
Prompts, doses and the injection are experiment 005's (its run.py is imported); patching is experiment 003's
(src/wsb/swap.py patched).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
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
sys.path.insert(0, str(HERE))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(o, p):
    json.dump(o, open(p, "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


class B:
    def __init__(self, model):
        from part_a import load_005, resolve_nonword, unembed_moments
        self.cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.R = R = load_005()
        self.c5 = c5 = R.Ctx(model)
        c5.words = json.load(open(ROOT / "005_forwarding_controls" / "results" / model / "words_resolved.json"))
        self.a = c5.arch
        self.dev = c5.dev
        self.out = HERE / "results" / model
        self.out.mkdir(parents=True, exist_ok=True)
        cb = self.cfg["part_b"]
        from wsb.bridges import single_token
        pool = [w for w in cb["pool"] if single_token(self.a.tok, w)]
        reps = [w for w in cb["pool_replacements"] if single_token(self.a.tok, w)]
        while len(pool) < len(cb["pool"]) and reps:
            pool.append(reps.pop(0))
        if self.dev:
            pool = pool[:8]
        rng = random.Random(cb["split_seed"])
        sh = list(pool)
        rng.shuffle(sh)
        h = len(sh) // 2
        self.words = dict(selection=sorted(sh[:h]), test=sorted(sh[h:]))
        nw = resolve_nonword(c5, self.cfg)
        sh = list(nw)
        rng.shuffle(sh)
        h = len(sh) // 2
        self.tokens = dict(selection=sh[:h], test=sh[h:])
        self.mu, self.Lc = unembed_moments(c5)
        self.n_dir = 50 if not self.dev else 6
        if self.dev:
            sel = ["france", "france_bridge_free"]
            tst = ["italy", "italy_bridge_free"]
        else:
            sel = cb["halves"]["selection"]["prompts"]
            tst = cb["halves"]["test"]["prompts"]
        self.halves = dict(selection=sel, test=tst)
        self.prompts = {}

    def register(self, name, pr, k, bridge, parts, dose_pr=None, dose_partner=None, coef=None, pool=None):
        """Add a prompt built elsewhere (e.g. from a question list in another experiment's config): its dose is the
        swap of `dose_partner` (default: the first partner) on `dose_pr` (default: this prompt), or `coef` if given
        ({layer: [n_clue] signed coefficients}). `pool` overrides the same-kind pool for the bridge measure."""
        if coef is None:
            coef = self.swap_coef(dose_pr or pr, dose_partner or parts[0][0], bridge)
        Q = self.R.answer_basis(self.c5, pr, parts[0][1], pr.L_read)
        self.prompts[name] = dict(pr=pr, k=k, coef=coef, Q=Q, parts=parts, bridge=bridge, pool=pool)
        return self.prompts[name]

    # ---- prompts and doses --------------------------------------------------------------------------
    def prompt(self, name):
        """(pr, coef of the first partner's swap, its expected answer, all partners) for a Part B prompt."""
        if name in self.prompts:
            return self.prompts[name]
        R, c5, cf = self.R, self.c5, self.c5.cfg
        if name.endswith("_bridge_free"):
            k = name[:-len("_bridge_free")]
            pr_main = c5.main_prompt(k)
            bf = dict(text=cf["bridge_free"]["york_screen"]["text"], clue=cf["bridge_free"]["york_screen"]["clue"]) \
                if k == "york" else cf["bridge_free"][k]
            cands = R.LETTERS if not self.dev else {w: [w] for w in [" P", " T", " E", " C", " F", " I", " R"]}
            orig, _ = R.top_answer(c5, cands, bf["text"])
            pr = R.side_prompt(c5, k, "bridge_free", bf["text"], bf["clue"], cands, orig, pr_main)
            parts = [(w, orig) for w in cf["partners"][k]]
            dose_pr, dose_parts = pr, parts
        elif name.startswith("york_") and name.split("_", 1)[1] in cf["york_questions"]:
            k = "york"
            spec = cf["york_questions"][name.split("_", 1)[1]]
            pr_main = c5.main_prompt(k)
            cands = {w: [w] for w in spec["answers"]}
            orig, _ = R.top_answer(c5, cands, spec["text"])
            pr = R.side_prompt(c5, k, name, spec["text"], cf["clue"][k], cands, orig, pr_main)
            parts = R.expected_for(c5, k, cands, spec["hop2"], cf["partners"][k])
            q = c5.Q[k]
            dose_pr, dose_parts = pr_main, R.expected_for(c5, k, q["cands"], q["hop2"], cf["partners"][k])
        else:
            k = name
            q = c5.Q[k]
            pr = c5.main_prompt(k)
            parts = R.expected_for(c5, k, q["cands"], q["hop2"], cf["partners"][k])
            dose_pr, dose_parts = pr, parts
        bridge = c5.Q[k]["bridge"][0]
        coef = self.swap_coef(dose_pr, dose_parts[0][0], bridge)
        exp_first = parts[0][1]
        Q = self.R.answer_basis(c5, pr, exp_first, pr.L_read)
        self.prompts[name] = dict(pr=pr, k=k, coef=coef, Q=Q, parts=parts, bridge=bridge)
        return self.prompts[name]

    @torch.no_grad()
    def swap_coef(self, pr, partner, bridge):
        R, c5 = self.R, self.c5
        a_dirs = {l: R.unit(R.lens_mean(c5, bridge, l)) for l in pr.window}
        b_dirs = {l: R.unit(R.lens_mean(c5, partner, l)) for l in pr.window}
        store = {}
        t = pr.first_tok(pr.orig)
        R.run_rows(c5, pr, 1, R.swap_hooks(self.a, pr.window, pr.clue, a_dirs, b_dirs, store), t, t)
        return {l: store[l] * float((b_dirs[l] - a_dirs[l]).norm()) for l in pr.window}

    # ---- directions -----------------------------------------------------------------------------------
    def directions(self, half, name):
        """Out-of-kind word pairs, unembedding-matched directions and non-word pairs for this half, read at L_read."""
        P = self.prompt(name)
        pr, a, R = P["pr"], self.a, self.R
        L = pr.L_read
        seed = self.cfg["part_b"]["split_seed"] + (0 if half == "selection" else 1)
        rng = random.Random(seed)
        ws = self.words[half]
        pairs = [(x, y) for x in ws for y in ws if x != y]
        rng.shuffle(pairs)
        pairs = pairs[:self.n_dir]
        lv = lambda w, l: R.lens_dir(self.c5, w, l)  # noqa: E731
        fam = {}
        fam["out_kind"] = dict(
            U={l: torch.stack([R.unit(lv(y, l) - lv(x, l)) for x, y in pairs]) for l in pr.window},
            that={l: torch.stack([lv(y, l) for x, y in pairs]) for l in pr.window},
            T=torch.stack([lv(y, L) for x, y in pairs]), O=torch.stack([lv(w, L) for w in ws]),
            own=[ws.index(y) for x, y in pairs], excl=[(ws.index(x), ws.index(y)) for x, y in pairs],
            names=[f"{x}->{y}" for x, y in pairs])
        g = torch.Generator().manual_seed(seed + 7)
        Z = torch.randn(self.n_dir, a.d, generator=g).to(a.device) @ self.Lc.T
        U = {l: R.unit(Z @ a.J(l)) for l in pr.window}
        T = R.unit(Z @ a.J(L))
        fam["unembed"] = dict(U=U, that=U, T=T, O=T, own=list(range(self.n_dir)), excl=[(j, j) for j in range(self.n_dir)],
                              names=[f"uz{j}" for j in range(self.n_dir)])
        tk = self.tokens[half]
        tp = [(x, y) for x in tk for y in tk if x != y]
        rng.shuffle(tp)
        tp = tp[:len(tk)]
        tv = {l: a.lens_vectors(l, tk) for l in sorted(set(pr.window) | {L})}
        ti = {t: i for i, t in enumerate(tk)}
        fam["non_word"] = dict(
            U={l: R.unit(tv[l][[ti[y] for x, y in tp]] - tv[l][[ti[x] for x, y in tp]]) for l in pr.window},
            that={l: tv[l][[ti[y] for x, y in tp]] for l in pr.window}, T=tv[L][[ti[y] for x, y in tp]], O=tv[L],
            own=[ti[y] for x, y in tp], excl=[(ti[x], ti[y]) for x, y in tp], names=[f"{x}->{y}" for x, y in tp])
        for f in fam.values():
            f["inj"] = torch.stack([P["coef"][l].mean() * (f["U"][l] * f["that"][l]).sum(-1) for l in pr.window]).mean(0)
            f["Tp"] = R.perp(f["T"], P["Q"])
            f["Op"] = R.perp(f["O"], P["Q"])
        return fam

    def transport(self, f, dH, rows=None):
        """Specificity per injected coefficient for each row: own read direction minus the median of the others."""
        rows = rows if rows is not None else list(range(dH.shape[0]))
        M = torch.einsum("rpd,wd->rw", dH, f["Op"]) / dH.shape[1]
        own = (dH * f["Tp"][rows][:, None]).sum(-1).mean(-1)
        out = []
        for j, r in enumerate(rows):
            ex = set(f["excl"][r])
            oth = torch.stack([M[j, i] for i in range(M.shape[1]) if i not in ex and i != f["own"][r]])
            out.append((own[j] - oth.median()) / f["inj"][r])
        return torch.stack(out)

    # ---- runs -----------------------------------------------------------------------------------------
    def units(self, pr):
        a = self.a
        out = []
        for l in range(min(pr.window), pr.L_read):
            kind = "softmax" if a.head_kind(l) in ("full", "gpt2") else "linear"
            out += [(kind, l, h) for h in range(a.head_layout(l)[1])]
        return out

    @torch.no_grad()
    def clean(self, name):
        from wsb.swap import record
        P = self.prompt(name)
        if "A" not in P:
            P["A"] = record(self.a, P["pr"].P)
            st = {}
            from wsb.hooks import capture_residuals
            with capture_residuals(self.a, [P["pr"].L_read], st, positions=P["pr"].readout):
                self.a.model(input_ids=torch.tensor([P["pr"].P.ids], device=self.a.device))
            P["hA"] = st[P["pr"].L_read][0].float()
        return P["A"], P["hA"]

    @torch.no_grad()
    def run_multi(self, name, f, rows, row_items):
        """One batch: row j injects direction rows[j] and patches row_items[j] (units / blocks) from the clean run."""
        from wsb.hooks import capture_residuals
        from wsb.swap import patched
        P = self.prompt(name)
        pr, a = P["pr"], self.a
        A, hA = self.clean(name)
        U = {l: f["U"][l][rows] for l in pr.window}
        prow = []
        for items in row_items:
            it = []
            for x in items:
                if x[0] == "mlp":
                    it += [("mlp", x[1], -1, p, 0) for p in pr.readout]
                else:
                    it += [("head", x[1], x[2], p, 0) for p in pr.readout]
            prow.append(it)
        st = {}
        ids = torch.tensor([pr.P.ids] * len(rows), device=a.device)
        with ExitStack() as es:
            es.enter_context(self.R.inject_hooks(a, pr.window, pr.clue, P["coef"], U))
            if any(prow):
                es.enter_context(patched(a, prow, [A], pr.n))
            es.enter_context(capture_residuals(a, [pr.L_read], st, positions=pr.readout))
            a.model(input_ids=ids)
        return st[pr.L_read].float() - hA[None]

    def nec_many(self, name, f, rows, sets, base, bs=128):
        """Necessity (ratio of sums over rows) of each set; sets are lists of units or ("mlp", l) blocks."""
        pairs = [(si, r) for si in range(len(sets)) for r in rows]
        T = torch.empty(len(pairs), device=self.a.device)
        for i in range(0, len(pairs), bs):
            ch = pairs[i:i + bs]
            dH = self.run_multi(name, f, [r for _, r in ch], [sets[si] for si, _ in ch])
            T[i:i + len(ch)] = self.transport(f, dH, [r for _, r in ch])
        T = T.reshape(len(sets), len(rows))
        b0 = base.sum()
        return [float((b0 - T[si].sum()) / b0) for si in range(len(sets))]

    @torch.no_grad()
    def run(self, name, f, rows, patch=None, mlp=None, sources=None, capture=None):
        """Injected rows, optionally patching attention units / MLP blocks at the readout tokens from `sources`
        (default: the clean run). Returns Delta h at L_read [R, 3, d] (and captured head outputs)."""
        from wsb.hooks import capture_residuals
        from wsb.swap import patched
        P = self.prompt(name)
        pr, a = P["pr"], self.a
        A, hA = self.clean(name)
        U = {l: f["U"][l][rows] for l in pr.window}
        items = []
        for kind, l, h in (patch or []):
            items += [("head", l, h, p, 0) for p in pr.readout]
        for l in (mlp or []):
            items += [("mlp", l, -1, p, 0) for p in pr.readout]
        srcs = [A]
        prow = [list(items) for _ in rows]
        if sources is not None:                                  # per-row sources (sufficiency)
            srcs = sources
            prow = [[(k_, l, i, p, j) for k_, l, i, p, _ in items] for j in range(len(rows))]
        st, cap = {}, {}
        ids = torch.tensor([pr.P.ids] * len(rows), device=a.device)
        with ExitStack() as es:
            es.enter_context(self.R.inject_hooks(a, pr.window, pr.clue, P["coef"], U) if U else ExitStack())
            if items:
                es.enter_context(patched(a, prow, srcs, pr.n))
            es.enter_context(capture_residuals(a, [pr.L_read], st, positions=pr.readout))
            if capture:
                for l in capture:
                    es.callback(a.head_layout(l)[0].register_forward_pre_hook(
                        lambda _m, args, l=l: cap.__setitem__(l, args[0].float().clone())).remove)
            a.model(input_ids=ids)
        dH = st[pr.L_read].float() - hA[None]
        return (dH, cap) if capture else dH

    def batched(self, name, f, rows, bs=None, **kw):
        bs = bs or self.cfg.get("batch_b", 64)
        outs = []
        for i in range(0, len(rows), bs):
            outs.append(self.transport(f, self.run(name, f, rows[i:i + bs], **kw), rows[i:i + bs]))
        return torch.cat(outs)

    def necessity(self, name, f, rows, S, base=None, mlp=None):
        T0 = base if base is not None else self.batched(name, f, rows)
        T1 = self.batched(name, f, rows, patch=S, mlp=mlp)
        return float((T0 - T1).sum() / T0.sum()), T0

    def attribution(self, name, f, rows):
        """Gradient of sum_r T_r w.r.t. each attention unit's output at the readout tokens, times its change."""
        from wsb.hooks import capture_residuals
        P = self.prompt(name)
        pr, a = P["pr"], self.a
        A, hA = self.clean(name)
        store = {}
        hs = []
        for l in range(min(pr.window), pr.L_read):
            def pre(_m, args, l=l):
                x = args[0]
                x.retain_grad()
                store[l] = x
            hs.append(a.head_layout(l)[0].register_forward_pre_hook(pre))
        st = {}
        U = {l: f["U"][l][rows] for l in pr.window}
        try:
            with torch.enable_grad():
                emb = a.embed(torch.tensor([pr.P.ids] * len(rows), device=a.device)).detach().requires_grad_(True)
                with ExitStack() as es:
                    es.enter_context(self.R.inject_hooks(a, pr.window, pr.clue, P["coef"], U))
                    es.enter_context(capture_residuals(a, [pr.L_read], st, positions=pr.readout, detach=False))
                    a.model(inputs_embeds=emb)
                dH = st[pr.L_read].float() - hA[None]
                T = self.transport(f, dH, rows)
                T.sum().backward()
        finally:
            for h in hs:
                h.remove()
        att = {}
        for l, x in store.items():
            _, H, hd = a.head_layout(l)
            g = x.grad[:, pr.readout].float()                               # [R, 3, H*hd]
            dz = x.detach()[:, pr.readout].float() - A["Z"][l][pr.readout][None]
            v = (g * dz).reshape(len(rows), 3, H, hd).sum((1, 3))           # [R, H]
            kind = "softmax" if a.head_kind(l) in ("full", "gpt2") else "linear"
            for h in range(H):
                att[(kind, l, h)] = float(v[:, h].sum() / T.detach().sum())
        return att


def ukey(u):
    return f"{'S' if u[0] == 'softmax' else 'G'}{u[1]}.{u[2]}"


def matched_null(S, all_units, rng, n):
    by = collections.defaultdict(list)
    for u in all_units:
        by[u[1]].append(u)
    out = []
    for _ in range(n):
        s, used = [], set(S)
        for u in S:
            pool = [v for v in by[u[1]] if v not in used] or by[u[1]]
            v = rng.choice(pool)
            used.add(v)
            s.append(v)
        out.append(s)
    return out


# ---- stages -------------------------------------------------------------------------------------------

def stage_b0(b):
    name = b.halves["selection"][0]
    f = b.directions("selection", name)["out_kind"]
    P = b.prompt(name)
    units = b.units(P["pr"])
    rows = list(range(min(8, b.n_dir)))
    sets = [[u] for u in units[:32]]
    b.clean(name)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    n = 0
    for S in sets:
        b.batched(name, f, rows, patch=S)
        n += len(rows)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    dt = time.time() - t0
    out = dict(rows=n, seconds=dt, ms_per_row=1000 * dt / n)
    jdump(out, b.out / "part_b0.json")
    log("B0", out)


def exact_units(b, name, att, rng):
    P = b.prompt(name)
    units = b.units(P["pr"])
    soft = [u for u in units if u[0] == "softmax"]
    lin = sorted([u for u in units if u[0] == "linear"], key=lambda u: -att.get(u, 0))
    top = lin[:b.cfg["part_b"]["b1"]["exact_linear_top"]]
    rest = [u for u in lin if u not in top]
    rnd_ = rng.sample(rest, min(b.cfg["part_b"]["b1"]["exact_linear_random"], len(rest)))
    return soft, top, rnd_


def rank_prompt(b, name, half, rng):
    """Attribution on all of this half's out-of-kind directions; exact necessity on 10 of them."""
    fam = b.directions(half, name)
    f = fam["out_kind"]
    rows = list(range(b.n_dir))
    att = collections.Counter()
    for i in range(0, len(rows), 25):
        for u, v in b.attribution(name, f, rows[i:i + 25]).items():
            att[u] += v
    soft, top, rnd_ = exact_units(b, name, att, rng)
    sub = rows[:b.cfg["part_b"]["b1"]["directions_per_family_per_prompt"]]
    T0 = b.batched(name, f, sub)
    us = soft + top + rnd_
    pr = b.prompt(name)["pr"]
    ls = list(range(min(pr.window), pr.L_read))
    vals = b.nec_many(name, f, sub, [[u] for u in us] + [[("mlp", l)] for l in ls], T0)
    nec = dict(zip(us, vals[:len(us)]))
    mlp = dict(zip(ls, vals[len(us):]))
    # recall check: how many of the random linear heads beat the 64th exact linear head
    thr = sorted([nec[u] for u in top])[0] if top else 0
    recall = dict(random_above_top64_min=sum(nec[u] > thr for u in rnd_), n_random=len(rnd_),
                  best_random=max([nec[u] for u in rnd_], default=None), top64_min=thr)
    return dict(att={ukey(u): v for u, v in att.items()}, nec={ukey(u): v for u, v in nec.items()},
                mlp=mlp, recall=recall, T0=float(T0.sum()))


def parse_u(s):
    return ("softmax" if s[0] == "S" else "linear", int(s[1:].split(".")[0]), int(s.split(".")[1]))


def stage_b1(b):
    rng = random.Random(b.cfg["seed"] + 51)
    p = b.out / "part_b1.json"
    res = json.load(open(p)) if p.exists() else {}
    for name in b.halves["selection"] + b.halves["test"]:          # test prompts too, for B4 (selection directions)
        if name in res:
            continue
        t0 = time.time()
        res[name] = rank_prompt(b, name, "selection", rng)
        res[name]["seconds"] = time.time() - t0
        jdump(res, p)
        top = sorted(res[name]["nec"].items(), key=lambda kv: -kv[1])[:5]
        log("B1", name, f"{res[name]['seconds']:.0f}s", "top", [(k, round(v, 3)) for k, v in top], "recall", res[name]["recall"])


def stage_b2(b):
    r1 = json.load(open(b.out / "part_b1.json"))
    sel = b.halves["selection"]
    need = 3 if not b.dev else 1
    top64 = {n: set(sorted(r1[n]["nec"], key=lambda k: -r1[n]["nec"][k])[:64]) for n in sel}
    allu = set(u for n in sel for u in r1[n]["nec"])
    mean = {u: float(np.mean([r1[n]["nec"].get(u, 0.0) for n in sel])) for u in allu}
    order = [u for u in sorted(allu, key=lambda u: -mean[u]) if sum(u in top64[n] for n in sel) >= need]
    sets = {str(k): order[:k] for k in b.cfg["part_b"]["set_sizes"]}
    out = dict(sets=sets, mean_necessity={u: mean[u] for u in order[:40]},
               membership={u: sum(u in top64[n] for n in sel) for u in order[:40]})
    jdump(out, b.out / "part_b2.json")
    log("B2 S", sets["10"], [round(mean[u], 3) for u in sets["10"]])


def stage_b3(b):
    from wsb.bridges import answer_prob
    from wsb.hooks import component_means, replaced
    r2 = json.load(open(b.out / "part_b2.json"))
    r1 = json.load(open(b.out / "part_b1.json"))
    S = [parse_u(u) for u in r2["sets"]["10"]]
    rng = random.Random(b.cfg["seed"] + 53)
    nnull = b.cfg["part_b"]["b3_null"]["n"] if not b.dev else 5
    out = {}
    if b.dev:
        passages = [b.a.tok("The quick brown fox jumps over the lazy dog near the river.", add_special_tokens=False)["input_ids"]] * 2
    else:
        s = json.load(open(ROOT / "001_broadcast_weights" / f"samples_{b.c5.model_name}.json"))
        passages = [p["ids"] for p in s["passages"]]
    means = component_means(b.a, passages)
    for name in b.halves["test"]:
        t0 = time.time()
        P = b.prompt(name)
        pr = P["pr"]
        units = b.units(pr)
        Sn = [u for u in S if u in units]
        fam = b.directions("test", name)
        f = fam["out_kind"]
        rows = list(range(b.n_dir))
        T0 = b.batched(name, f, rows)
        r = dict(n_S_in_range=len(Sn), T0_sum=float(T0.sum()))
        nulls = matched_null(Sn, units, rng, nnull)
        curve_sets = {k: [u for u in map(parse_u, v) if u in units] for k, v in r2["sets"].items()}
        own = sorted(r1[name]["nec"], key=lambda k: -r1[name]["nec"][k])[:10]
        ls = list(range(min(pr.window), pr.L_read))
        allsets = [Sn] + nulls + list(curve_sets.values()) + [[parse_u(u) for u in own]] + [[("mlp", l)] for l in ls]
        vals = b.nec_many(name, f, rows, allsets, T0)
        r["necessity"] = vals[0]
        nv = vals[1:1 + len(nulls)]
        r.update(null_p95=float(np.quantile(nv, 0.95)), null_median=float(np.median(nv)), null_max=float(np.max(nv)))
        o = 1 + len(nulls)
        r["curve"] = dict(zip(curve_sets, vals[o:o + len(curve_sets)]))
        o += len(curve_sets)
        r["own_top10"] = own
        r["own_top10_necessity"] = vals[o]
        r["mlp"] = dict(zip(ls, vals[o + 1:]))
        # sufficiency: S's outputs from the injected run copied into the un-injected run
        suff = []
        A, hA = b.clean(name)
        for i in range(0, len(rows), 32):
            rr = rows[i:i + 32]
            dH, cap = b.run(name, f, rr, capture=sorted({u[1] for u in Sn}))
            Tinj = b.transport(f, dH, rr)
            srcs = [dict(Z={l: cap[l][j] for l in cap}, N={}, M={}) for j in range(len(rr))]
            f0 = dict(f, U={l: f["U"][l] * 0 for l in pr.window})
            dHs = b.run(name, f0, rr, patch=Sn, sources=srcs)
            suff.append((b.transport(f, dHs, rr), Tinj))
        r["sufficiency"] = float(sum(x.sum() for x, _ in suff) / sum(y.sum() for _, y in suff))
        # non-word transport
        g = fam["non_word"]
        nr = list(range(len(g["names"])))
        r["nonword_necessity"], Tn = b.necessity(name, g, nr, Sn)
        r["nonword_T0_sum"] = float(Tn.sum())
        # the real bridge swaps (main questions): S's necessity for the swap's specificity
        if not name.endswith("_bridge_free"):
            r["bridge"] = bridge_necessity(b, name, Sn, nulls)
        # clean answers: Delta log P with S mean-ablated (means over WikiText), at every prompt position
        comps = [("head", l, h) for _, l, h in Sn]
        p0 = answer_prob(b.a, pr.text, pr.cands[pr.orig])
        p1 = answer_prob(b.a, pr.text, pr.cands[pr.orig], lambda n: replaced(b.a, comps, means, list(range(n))))
        r["clean_dlogP"] = float(math.log(max(p1, 1e-12)) - math.log(max(p0, 1e-12)))
        r["seconds"] = time.time() - t0
        out[name] = r
        jdump(out, b.out / "part_b3.json")
        log("B3", name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                         if k in ("necessity", "null_p95", "sufficiency", "nonword_necessity", "clean_dlogP",
                                  "own_top10_necessity", "seconds")})
    verdict(b, out)


@torch.no_grad()
def bridge_necessity(b, name, S, nulls):
    """S's necessity for the bridge swap's specificity (partner vs same-kind pool words), over the 3 partners."""
    from wsb.hooks import capture_residuals
    from wsb.swap import patched
    R, c5, a = b.R, b.c5, b.a
    P = b.prompt(name)
    pr = P["pr"]
    A, hA = b.clean(name)
    pool = P.get("pool") or c5.words["same_kind"][P["k"]]

    def T_of(partner, exp, patch):
        a_dirs = {l: R.unit(R.lens_mean(c5, P["bridge"], l)) for l in pr.window}
        b_dirs = {l: R.unit(R.lens_mean(c5, partner, l)) for l in pr.window}
        Q = R.answer_basis(c5, pr, exp, pr.L_read)
        rows = [[("head", l, h, p, 0) for _, l, h in s for p in pr.readout] for s in patch]
        store, st = {}, {}
        ids = torch.tensor([pr.P.ids] * len(patch), device=a.device)
        with ExitStack() as es:
            es.enter_context(swap_hooks_batched(R, a, pr.window, pr.clue, a_dirs, b_dirs, store))
            es.enter_context(patched(a, rows, [A], pr.n))
            es.enter_context(capture_residuals(a, [pr.L_read], st, positions=pr.readout))
            a.model(input_ids=ids)
        dH = st[pr.L_read].float() - hA[None]
        t = R.perp(R.lens_dir(c5, partner, pr.L_read)[None], Q)[0]
        O = R.perp(torch.stack([R.lens_dir(c5, w, pr.L_read) for w in pool]), Q)
        own = (dH * t).sum(-1).mean(-1)
        oth = torch.einsum("rpd,wd->rw", dH, O).mean(-1) if False else (torch.einsum("rpd,wd->rw", dH, O) / 3)
        inj = float(torch.stack([store[l].mean() * float((b_dirs[l] - a_dirs[l]).norm())
                                 * float(R.unit(b_dirs[l] - a_dirs[l]) @ R.lens_dir(c5, partner, l)) for l in pr.window]).mean())
        return (own - oth.median(-1).values) / inj

    sets = [[]] + [S] + nulls
    tot = torch.zeros(len(sets), device=a.device)
    for w, exp in P["parts"]:
        vals = []
        for i in range(0, len(sets), 32):
            vals.append(T_of(w, exp, sets[i:i + 32]))
        tot += torch.cat(vals)
    nec = (tot[0] - tot[1:]) / tot[0]
    return dict(T0_sum=float(tot[0]), necessity=float(nec[0]), null_p95=float(torch.quantile(nec[1:], 0.95)),
                null_median=float(nec[1:].median()))


from contextlib import contextmanager  # noqa: E402


@contextmanager
def swap_hooks_batched(R, arch, layers, pos, a_dirs, b_dirs, store):
    """The move edit for every batch row (005's swap_hooks edits row 0 only); records row 0's coefficients."""
    hs = []
    for l in layers:
        def hook(_m, _i, o, l=l):
            x = (o[0] if isinstance(o, tuple) else o).clone()
            h = x[:, pos].float()
            cc = h @ a_dirs[l]
            x[:, pos] = (h + cc[..., None] * (b_dirs[l] - a_dirs[l])).to(x.dtype)
            store[l] = cc[0].detach()
            return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
        hs.append(arch.blocks[l].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def verdict(b, out):
    tst = [n for n in b.halves["test"] if n in out]
    above = {n: out[n]["necessity"] > out[n]["null_p95"] for n in tst}
    n_shared = sum(above[n] and out[n]["necessity"] >= 0.5 for n in tst)
    n_partly = sum(above[n] and out[n]["necessity"] >= 0.2 for n in tst)
    n_inside = sum(not above[n] for n in tst)
    need = 4 if not b.dev else 1
    label = ("shared" if n_shared >= need else "partly shared" if n_partly >= need else
             "not shared" if n_inside >= (3 if not b.dev else 1) else "mixed")
    good = sum(out[n]["necessity"] >= 0.7 * out[n]["own_top10_necessity"] for n in tst)
    wsel = sum(out[n]["nonword_necessity"] < 0.5 * out[n]["necessity"] for n in tst)
    mains = [n for n in tst if "bridge" in out[n]]
    cb = sum(out[n]["bridge"]["necessity"] >= 0.3 and out[n]["bridge"]["necessity"] > out[n]["bridge"]["null_p95"] for n in mains)
    v = dict(label=label, n_shared=n_shared, n_partly=n_partly, n_inside_null=n_inside,
             as_good_as_prompt_specific=good >= need, n_as_good=good,
             word_selective=wsel >= need, n_word_selective=wsel,
             carries_bridges=cb >= (2 if not b.dev else 1), n_carries=cb,
             curve={n: out[n]["curve"] for n in tst})
    jdump(v, b.out / "part_b_verdict.json")
    log("VERDICT", v)


def stage_b4(b):
    r1 = json.load(open(b.out / "part_b1.json"))
    r2 = json.load(open(b.out / "part_b2.json"))
    names = b.halves["selection"] + b.halves["test"]
    tops = {n: sorted(r1[n]["nec"], key=lambda k: -r1[n]["nec"][k])[:10] for n in names}
    tops["S"] = r2["sets"]["10"]
    rng = random.Random(b.cfg["seed"] + 54)
    allu = {}
    for n in names:
        allu[n] = [ukey(u) for u in b.units(b.prompt(n)["pr"])]

    def jac(x, y):
        x, y = set(x), set(y)
        return len(x & y) / len(x | y) if x | y else float("nan")
    by_layer = collections.defaultdict(list)
    for n in names:
        for u in allu[n]:
            if u not in by_layer[(u[0], parse_u(u)[1])]:
                by_layer[(u[0], parse_u(u)[1])].append(u)

    def perm(s):
        return [rng.choice(by_layer[(u[0], parse_u(u)[1])]) for u in s]
    keys = list(tops)
    M, N = {}, {}
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            M[f"{x}|{y}"] = jac(tops[x], tops[y])
            N[f"{x}|{y}"] = float(np.quantile([jac(perm(tops[x]), perm(tops[y])) for _ in range(1000)], 0.95))
    jdump(dict(tops=tops, jaccard=M, null_p95=N), b.out / "part_b4.json")
    log("B4", {k: (round(v, 2), round(N[k], 2)) for k, v in M.items() if "S" in k.split("|")})


def main():
    if "--reference-kernel" in sys.argv:
        sys.modules["fla"] = None
        sys.argv.remove("--reference-kernel")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--stages", nargs="+", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    b = B(args.model or cfg["model"])
    jdump(dict(words=b.words, tokens={k: [b.a.tok.decode([t]) for t in v] for k, v in b.tokens.items()},
               halves=b.halves), b.out / "part_b_setup.json")
    for s in args.stages:
        t0 = time.time()
        log("stage", s)
        globals()[f"stage_{s}"](b)
        log("stage", s, f"done in {time.time() - t0:.0f}s")
    log("DONE")


if __name__ == "__main__":
    main()
