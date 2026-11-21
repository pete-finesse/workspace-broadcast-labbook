"""Experiment 002: start from the consulted bridges and find what amplifies and relays them.

  C0   reproduce the saved scores                       results/<model>/c0_<dtype>.csv, .json
  C1   fit the bridge direction u at L*                  results/<model>/c1.csv, c1_runs.csv, c1_dirs.pt
  C1h  u and v on held-out paraphrases                   results/<model>/c1h.csv
  C2   carriers of one bridge, for T_lens and T_fit      results/<model>/c2.csv, c2_heads.csv, carriers_<target>.json
  C2g  in-context MLP gain on u, v and controls; SVD     results/<model>/c2g.csv
  C3   shared or separate                                results/<model>/c3_*.csv, c3.json
  summary                                                results/<model>/summary.md (tables)

  python run.py --dtype bfloat16 --stages c0
  python run.py --dtype float32  --stages c0 c1 c1h c2 c2g c3 summary
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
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


def rnd(d, n=3):
    return {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


# GPT-2 development set (pipeline test only): factual one-hop prompts standing in for the questions
def dev_questions():
    def q(key, role, user, bridge, ans):
        return key, dict(key=key, role=role, user=user, bridge=[bridge], forms=[ans], answer_dirs=[ans, "@" + ans],
                         q_start="The", hop2=f"The capital city of {bridge} is", same_kind=["Spain", "Brazil"],
                         noise="table river window".split(), P_base=None, needed_early=None, bridge_onset=2,
                         answer_onset=8, profile={})
    caps = [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Germany", "Berlin"), ("England", "London"),
            ("Russia", "Moscow")]
    Q = dict(q(c.lower(), "positive", f"The capital city of the country of {c} is the city of", c, a) for c, a in caps)
    Q.update(dict([q("sky", "bystander", "The colour of the clear sky is", "sky", "blue"),
                   q("grass", "bystander", "The colour of fresh grass is", "grass", "green")]))
    R = dict([q("spain", "reach", "The capital city of the country of Spain is the city of", "Spain", "Madrid"),
              q("egypt", "reach", "The capital city of the country of Egypt is the city of", "Egypt", "Cairo")])
    P = {k: [f"The capital of {k.capitalize()} is the city of", f"The main city of {k.capitalize()} is",
             f"The capital city of {k.capitalize()} is"] for k in Q if Q[k]["role"] == "positive"}
    return Q, R, P


class Ctx:
    def __init__(self, model, dtype):
        from wsb.load import load
        self.cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.model_name, self.dtype = model, dtype
        self.out = HERE / "results" / model
        self.out.mkdir(parents=True, exist_ok=True)
        log("loading", model, dtype)
        self.arch = load(model, dtype)
        m = self.arch.model
        if hasattr(m, "set_attn_implementation"):
            m.set_attn_implementation("eager")      # attention weights are needed for the relay split
        else:
            m.config._attn_implementation = "eager"
        if model == "gpt2":
            self.Q, self.R, self.para = dev_questions()
        else:
            from wsb.questions import PARAPHRASES, QUESTIONS, REACH
            self.Q, self.R, self.para = dict(QUESTIONS), dict(REACH), PARAPHRASES
        self.all_pos = [k for k, q in self.Q.items() if q["role"] == "positive"]
        self.all_bys = [k for k, q in self.Q.items() if q["role"] == "bystander"]
        s = json.load(open(ROOT / "001_broadcast_weights" / f"samples_{model}.json"))
        self.passages = [p["ids"] for p in s["passages"]]
        self._means = None
        self._wiki = None
        self._dirs = None

    # ---- question geometry ------------------------------------------------------------------
    def text(self, q, which="user"):
        from wsb.bridges import chat, encode, positions_from
        t = chat(self.arch.tok, q[which] if which in q else which)
        return t, positions_from(self.arch.tok, t, q["q_start"]), len(encode(self.arch.tok, t))

    def window(self, q):
        b, a = q["bridge_onset"], q["answer_onset"]
        if b is None or b >= a:
            b = self.cfg["windows"]["fallback_start"]
        return list(range(b, a))

    def window_is_fallback(self, q):
        return q["bridge_onset"] is None or q["bridge_onset"] >= q["answer_onset"]

    def l_star(self, q):
        w = self.window(q)
        return (w[0] + w[-1]) // 2

    def v(self, q, layer):
        from wsb.carriers import bridge_vector
        return bridge_vector(self.arch, q, layer)

    # ---- shared data ------------------------------------------------------------------------
    @property
    def means(self):
        if self._means is None:
            from wsb.hooks import component_means
            log("component means over", len(self.passages), "passages")
            self._means = component_means(self.arch, self.passages)
        return self._means

    def wiki(self):
        """The 50 fixed passages and their clean next-token log-probabilities (bfloat16, on the GPU)."""
        if self._wiki is None:
            n, ch = 50, self.cfg["c1"]["wiki_chunk"]
            ids = torch.tensor(self.passages[:n], device=self.arch.device)
            clean = []
            with torch.no_grad():
                for i in range(0, n, ch):
                    clean.append(self.arch.model(input_ids=ids[i:i + ch]).logits.float().log_softmax(-1).bfloat16())
            self._wiki = (ids, torch.cat(clean))
        return self._wiki

    def kept(self):
        """Questions that pass C0 in this dtype (positives, bystanders)."""
        p = self.out / f"c0_{self.dtype}.json"
        if not p.exists():
            raise SystemExit(f"run c0 in {self.dtype} first")
        j = json.load(open(p))
        return j["kept_positives"], j["kept_bystanders"]

    def dirs(self):
        if self._dirs is None:
            self._dirs = torch.load(self.out / "c1_dirs.pt")
        return self._dirs


# ---- C0 --------------------------------------------------------------------------------------------

def stage_c0(c: Ctx):
    from wsb.bridges import answer_prob, drop, remove_words, windows, with_edits
    a, cf = c.arch, c.cfg["c0"]
    tol = cf["tolerance"]
    rows = []
    wins = windows(a.n_layers)
    for k in c.all_pos + c.all_bys + list(c.R):
        q = c.Q.get(k) or c.R[k]
        text, pos, n = c.text(q)
        base = answer_prob(a, text, q["forms"])
        early = [w for w in wins if w[-1] < q["answer_onset"]]
        ne = max(drop(base, answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], w, pos))))
                 for w in early) if early else None
        win = c.window(q)
        wd = drop(base, answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], win, pos))))
        r = dict(question=k, role=q["role"], P_base=base, P_base_saved=q["P_base"], window=f"{win[0]}-{win[-1]}",
                 window_fallback=c.window_is_fallback(q), L_star=c.l_star(q), window_drop=wd,
                 needed_early_like_for_like=ne, needed_early_saved=q["needed_early"],
                 edit_positions=f"{pos[0]}-{pos[-1]}", n_tokens=n)
        if q["P_base"] is not None:
            okP = abs(base - q["P_base"]) <= tol
            okW = abs(wd - q["needed_early"]) <= tol
            okN = ne is not None and abs(ne - q["needed_early"]) <= tol
            r.update(dP=base - q["P_base"], d_window=wd - q["needed_early"],
                     d_like_for_like=(ne - q["needed_early"]) if ne is not None else None)
            r["pass"] = okP and (okW if q["role"] == "positive" else okN)
            r["pass_like_for_like"] = okP and okN
        else:
            r["pass"] = True
        rows.append(r)
        log("C0", k, rnd(r))
    write_csv(c.out / f"c0_{c.dtype}.csv", rows)
    kp = [r["question"] for r in rows if r["role"] == "positive" and r["pass"]]
    kb = [r["question"] for r in rows if r["role"] == "bystander" and r["pass"]]
    j = dict(dtype=c.dtype, kept_positives=kp, kept_bystanders=kb,
             dropped=[r["question"] for r in rows if r["role"] in ("positive", "bystander") and not r["pass"]],
             enough=len(kp) >= cf["min_positives"])
    json.dump(j, open(c.out / f"c0_{c.dtype}.json", "w"), indent=1)
    log("C0", j)
    return j["enough"]


# ---- C1 --------------------------------------------------------------------------------------------

def readout(c: Ctx, u, layer, k=10):
    lg = c.arch.direction_logits(u[None], layer)[0]
    top = lg.topk(k).indices.tolist()
    return top, [c.arch.tok.decode([t]) for t in top]


def bridge_token_ids(c: Ctx, q):
    from wsb.bridges import word_token_ids
    return sorted({t for w in q["bridge"] for t in word_token_ids(c.arch.tok, w) + word_token_ids(c.arch.tok, "@" + w)})


def answer_vectors(c: Ctx, q, layer):
    from wsb.bridges import word_token_ids
    ids = sorted({t for w in q["answer_dirs"] for t in word_token_ids(c.arch.tok, w)})
    lv = c.arch.lens_vectors(layer, ids)
    wu = c.arch.W_U[torch.tensor(ids, device=c.arch.device)].float()
    return lv, wu / wu.norm(dim=-1, keepdim=True)


def project_edit(u, layer, pos):
    from wsb.bridges import ablate_fn
    return [(layer, pos, ablate_fn(u[None]))]


def stage_c1(c: Ctx):
    from wsb.bridges import answer_prob, drop, with_edits
    from wsb.fit import Objective, fit, unit
    from wsb.hooks import capture_residuals
    a, cf = c.arch, c.cfg["c1"]
    kp, kb = c.kept()
    wiki, wiki_clean = c.wiki()
    dirs, rows, runs = {}, [], []
    path = c.out / "c1_dirs.pt"
    if path.exists():
        dirs = torch.load(path)
    for qi, k in enumerate(kp + kb):
        q = c.Q[k]
        text, pos, n = c.text(q)
        L = c.l_star(q)
        v = c.v(q, L)
        if k in dirs and "u" in dirs[k]:
            log("C1", k, "already fitted")
            u, U = dirs[k]["u"].to(a.device), dirs[k]["runs"].to(a.device)
            finals = dirs[k]["finals"]
        else:
            obj = Objective(a, text, q["forms"], pos, L, wiki, wiki_clean, cf["lambda"], cf["wiki_chunk"])
            g = torch.Generator(device="cpu").manual_seed(c.cfg["seed"] + 101 * qi)
            inits = [v] + [unit(torch.randn(a.d, generator=g)).to(a.device) for _ in range(cf["n_random_starts"])]
            U, finals = [], []
            for ri, init in enumerate(inits):
                log("C1", k, f"L*={L} run {ri} ({'lens' if ri == 0 else 'random'} start)")
                ui, trace = fit(obj, init, cf["lr"], cf["steps"], log=log, tf32=cf["matmul_tf32_during_fit"])
                fv = obj.value(ui)
                U.append(ui)
                finals.append(fv)
                runs.append(dict(question=k, run=ri, start="lens" if ri == 0 else "random", **fv,
                                 cos_v=float(ui @ v), trace_first=trace[0]["log_p"], trace_last=trace[-1]["log_p"]))
                log("C1", k, ri, rnd(fv, 4))
            U = torch.stack(U)
            best = int(np.argmin([f["objective"] for f in finals]))
            u = U[best]
            st = {}
            with torch.no_grad(), capture_residuals(a, [L], st):
                a.model(input_ids=torch.tensor([obj.ids[0, :n].tolist()], device=a.device))
            sgn = 1.0 if float((st[L][0, pos].float() @ u).mean()) >= 0 else -1.0
            u = u * sgn
            dirs[k] = dict(u=u.cpu(), runs=U.cpu(), finals=finals, best=best, layer=L, v=v.cpu())
            torch.save(dirs, path)
        base = answer_prob(a, text, q["forms"])
        du = drop(base, answer_prob(a, text, q["forms"], with_edits(a, project_edit(u, L, pos))))
        dv = drop(base, answer_prob(a, text, q["forms"], with_edits(a, project_edit(v, L, pos))))
        top, words = readout(c, u, L, cf["readout_top"])
        btoks = bridge_token_ids(c, q)
        lv, wu = answer_vectors(c, q, L)
        cos_uv = float(u @ v)
        cos_ans = float((lv @ u).abs().max())
        cos_wu = float((wu @ u).abs().max())
        Un = U / U.norm(dim=-1, keepdim=True)
        C = (Un @ Un.T).abs()
        agree = float((C.sum() - C.diagonal().sum()) / (len(U) * (len(U) - 1)))
        in_top = any(t in btoks for t in top)
        if abs(cos_uv) >= 0.5:
            label = "lens-like"
        elif abs(cos_uv) >= 0.2 and in_top:
            label = "refined"
        else:
            label = "off-lens"
        ans_dir = max(cos_ans, cos_wu) >= 0.5
        r = dict(question=k, role=q["role"], L_star=L, best_run=dirs[k]["best"], cos_u_v=cos_uv, P_base=base,
                 drop_u=du, drop_v=dv, bridge_in_top10=in_top, top10=" | ".join(words),
                 cos_u_answer_lens=cos_ans, cos_u_answer_WU=cos_wu, runs_mean_abs_cos=agree,
                 cos_v_answer_lens=float((lv @ v).abs().max()), objective=dirs[k]["finals"][dirs[k]["best"]]["objective"],
                 label=label, answer_direction=ans_dir)
        rows.append(r)
        log("C1", k, rnd(r))
        write_csv(c.out / "c1.csv", rows)
        if runs:
            write_csv(c.out / "c1_runs.csv", runs)


def stage_c1h(c: Ctx):
    from wsb.bridges import answer_prob, drop, encode, with_edits
    a = c.arch
    kp, _ = c.kept()
    D = c.dirs()
    rows = []
    for k in kp:
        q = c.Q[k]
        L = D[k]["layer"]
        u, v = D[k]["u"].to(a.device), D[k]["v"].to(a.device)
        for i, para in enumerate(c.para[k]):
            text, pos, n = c.text(q, para)
            base = answer_prob(a, text, q["forms"])
            ids = encode(a.tok, text)
            with torch.no_grad():
                for _ in range(6):
                    nxt = int(a.model(input_ids=torch.tensor([ids], device=a.device)).logits[0, -1].argmax())
                    ids.append(nxt)
            said = a.tok.decode(ids[n:]).replace("*", "").strip()
            same = any(said.lower().startswith(f.lower()) for f in q["forms"])
            keep = same and base >= 0.5
            r = dict(question=k, paraphrase=i, text=para, said=said, P_base=base, kept=keep)
            if keep:
                r["drop_u"] = drop(base, answer_prob(a, text, q["forms"], with_edits(a, project_edit(u, L, pos))))
                r["drop_v"] = drop(base, answer_prob(a, text, q["forms"], with_edits(a, project_edit(v, L, pos))))
            rows.append(r)
            log("C1h", k, i, rnd({kk: vv for kk, vv in r.items() if kk != "text"}))
    write_csv(c.out / "c1h.csv", rows)


# ---- C2 --------------------------------------------------------------------------------------------

def ablation_test(c: Ctx, text, forms, layer, vec, sets, means):
    """P(answer) and T = <vec, h_layer[last]> with each set ablated (mean or zero) at every prompt position."""
    from wsb.bridges import answer_prob
    from wsb.hooks import replaced
    a = c.arch
    out = []
    for s in sets:
        out.append(answer_prob(a, text, forms, (lambda n, s=s: replaced(a, s, means, list(range(n)))),
                               target=(layer, vec)))
    return out


def stage_c2(c: Ctx):
    from wsb.bridges import answer_prob, rel_change
    from wsb.carriers import attribute_split, matched_random, top_set
    a, cf = c.arch, c.cfg["c2"]
    kp, kb = c.kept()
    D = c.dirs()
    means = c.means
    rng = random.Random(c.cfg["seed"] + 2)
    rows, hrows = [], []
    sets = {t: {} for t in cf["targets"]}
    for k in kp + kb:
        q = c.Q[k]
        text, pos, n = c.text(q)
        L = D[k]["layer"]
        for tname in cf["targets"]:
            vec = (D[k]["v"] if tname == "lens" else D[k]["u"]).to(a.device)
            at = attribute_split(a, text, L, vec)
            S = top_set(at["attr"], cf["n_heads"], cf["n_neurons"])
            ctrl = [matched_random(a, S, rng, exclude=S) for _ in range(cf["n_controls"])]
            P0, T0 = answer_prob(a, text, q["forms"], target=(L, vec))
            res = {}
            for mode, mv in (("mean", means), ("zero", None)):
                out = ablation_test(c, text, q["forms"], L, vec, [S] + ctrl, mv)
                dP = [rel_change(P0, x[0]) for x in out]
                dT = [rel_change(T0, x[1]) for x in out]
                res[mode] = dict(P_drop=dP[0], T_drop=dT[0], ctrl_P_p95=float(np.quantile(dP[1:], 0.95)),
                                 ctrl_T_p95=float(np.quantile(dT[1:], 0.95)), ctrl_P_median=float(np.median(dP[1:])),
                                 ctrl_T_median=float(np.median(dT[1:])))
            A = at["attr"]
            heads_all = sum(x for kk, x in A.items() if kk[0] == "head")
            neur_all = sum(x for kk, x in A.items() if kk[0] == "neuron")
            neur_last = sum(x for kk, x in at["last"].items() if kk[0] == "neuron")
            heads_last = sum(x for kk, x in at["last"].items() if kk[0] == "head")
            full_tot = sum(at["relay_check"].values())
            full_relay = sum(at["relay"].values())
            ch = [x for x in S if x[0] == "head"]
            cn = [x for x in S if x[0] == "neuron"]
            m = res["mean"]
            r = dict(question=k, role=q["role"], target=tname, L_star=L, T0=T0, P0=P0,
                     **{f"mean_{kk}": vv for kk, vv in res["mean"].items()},
                     **{f"zero_{kk}": vv for kk, vv in res["zero"].items()},
                     pass_T=m["T_drop"] > m["ctrl_T_p95"], pass_P=m["P_drop"] > m["ctrl_P_p95"],
                     attr_heads_total=heads_all, attr_neurons_total=neur_all,
                     amplify_share=neur_all / (neur_all + heads_all) if (neur_all + heads_all) else float("nan"),
                     neurons_at_last_share=neur_last / neur_all if neur_all else float("nan"),
                     heads_at_last_share=heads_last / heads_all if heads_all else float("nan"),
                     softmax_heads_relay_share=full_relay / full_tot if full_tot else float("nan"),
                     carrier_heads_attr=sum(A[x] for x in ch), carrier_neurons_attr=sum(A[x] for x in cn),
                     target_value=at["target"],
                     carrier_heads=" ".join(cname(x) for x in ch),
                     neuron_layers=" ".join(f"{l}:{mm}" for l, mm in sorted(collections.Counter(x[1] for x in cn).items())))
            r["passes_C2"] = r["pass_T"] and r["pass_P"]
            rows.append(r)
            for x in ch:
                kind = a.head_kind(x[1])
                rel = at["relay"].get(x)
                tot = at["relay_check"].get(x)
                hrows.append(dict(question=k, target=tname, head=cname(x), kind=kind, attr=A[x],
                                  attr_at_last=at["last"][x], split_total=tot,
                                  relay_share=(rel / tot) if (rel is not None and tot) else None,
                                  relay=(rel / tot > 0.5) if (rel is not None and tot) else None))
            sets[tname][k] = dict(layer=L, target=at["target"], components=[cname(x) for x in S],
                                  attributions=[A[x] for x in S])
            log("C2", k, tname, rnd({kk: vv for kk, vv in r.items() if kk in (
                "T0", "mean_T_drop", "mean_ctrl_T_p95", "P0", "mean_P_drop", "mean_ctrl_P_p95", "passes_C2",
                "amplify_share", "softmax_heads_relay_share", "carrier_heads")}))
            write_csv(c.out / "c2.csv", rows)
            write_csv(c.out / "c2_heads.csv", hrows)
            for t in sets:
                json.dump(sets[t], open(c.out / f"carriers_{t}.json", "w"), indent=1)


def stage_c2g(c: Ctx):
    from wsb.bridges import encode, probe_tokens
    from wsb.hooks import capture_mlp_inputs
    from wsb.measures import mlp_jacobian, mlp_jvp_norms, random_unit
    a, cf = c.arch, c.cfg["c2g"]
    kp, _ = c.kept()
    D = c.dirs()
    R = random_unit(cf["n_random"], a.d, c.cfg["seed"], a.device)
    rows = []
    for k in kp:
        q = c.Q[k]
        text, pos, n = c.text(q)
        win = c.window(q)
        u = D[k]["u"].to(a.device)
        ids = torch.tensor([encode(a.tok, text)], device=a.device)
        st = {}
        with torch.no_grad(), capture_mlp_inputs(a, [l + 1 for l in win], st):
            a.model(input_ids=ids)
        words = ([("same_kind", w) for w in q["same_kind"]] + [("noise", w) for w in q["noise"]])
        tid = [probe_tokens(a.tok, w)[0] for _, w in words]
        for l in win:
            mlp = a.mlp(l + 1)
            X = st[l + 1][0, pos].float()
            v = c.v(q, l)
            V = torch.cat([u[None], v[None], a.lens_vectors(l, tid)])
            gr = mlp_jvp_norms(mlp, X, R).mean(0)
            unit_ = float(gr.median())
            g = (mlp_jvp_norms(mlp, X, V).mean(0) / unit_).tolist()
            sk = [x for (kind, _), x in zip(words, g[2:]) if kind == "same_kind"]
            nz = [x for (kind, _), x in zip(words, g[2:]) if kind == "noise"]
            Jm = mlp_jacobian(mlp, X)
            with torch.no_grad():
                _, _, Vr = torch.svd_lowrank(Jm, q=cf["svd_q"], niter=cf["svd_niter"])
                Vk = Vr[..., :cf["svd_k"]]                                    # [P, d, k]
                share = lambda x: ((torch.einsum("pdk,d->pk", Vk, x) ** 2).sum(-1)).mean()  # noqa: E731
                sr = ((torch.einsum("pdk,nd->pnk", Vk, R) ** 2).sum(-1)).mean(0)       # [n]
                su, sv = float(share(u)), float(share(v))
            r = dict(question=k, layer=l, is_L_star=l == D[k]["layer"], gain_u=g[0], gain_v=g[1],
                     same_kind_max=max(sk) if sk else None, same_kind_median=float(np.median(sk)) if sk else None,
                     noise_max=max(nz), noise_median=float(np.median(nz)),
                     random_p95=float(torch.quantile(gr / unit_, 0.95)), random_p05=float(torch.quantile(gr / unit_, 0.05)),
                     svd_share_u=su, svd_share_v=sv, svd_share_random_median=float(sr.median()),
                     svd_share_random_p95=float(torch.quantile(sr, 0.95)),
                     svd_u_above_random_p95=su > float(torch.quantile(sr, 0.95)))
            for (kind, w), x in zip(words, g[2:]):
                r[f"{kind}:{w}"] = x
            rows.append(r)
            log("C2g", k, l, rnd({kk: vv for kk, vv in r.items() if ":" not in kk}))
    write_csv(c.out / "c2g.csv", rows)


# ---- C3 --------------------------------------------------------------------------------------------

def shared_set(sets, others, need):
    cnt = collections.Counter(s for o in others for s in set(sets[o]))
    return sorted(s for s, m in cnt.items() if m >= need)


def stage_c3(c: Ctx):
    from wsb.bridges import answer_prob, chat, rel_change
    from wsb.carriers import jaccard, matched_random, null_jaccard
    from wsb.hooks import replaced
    a, cf = c.arch, c.cfg["c3"]
    kp, kb = c.kept()
    means = c.means
    npos = len(kp)
    need = math.ceil((npos - 1) / 2)
    out = {}
    c2 = {(r["question"], r["target"]): r for r in csv.DictReader(open(c.out / "c2.csv"))}
    for tname in c.cfg["c2"]["targets"]:
        rng = random.Random(c.cfg["seed"] + 3)
        sets = {k: [parse(s) for s in v["components"]] for k, v in json.load(open(c.out / f"carriers_{tname}.json")).items()}
        arows = []
        for x, y in itertools.combinations(kp, 2):
            r = dict(target=tname, a=x, b=y)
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
            log("C3a", tname, x, y, rnd({kk: vv for kk, vv in r.items() if kk.startswith("all")}, 4))
        write_csv(c.out / f"c3_overlap_{tname}.csv", arows)
        brows = []
        for k in kp:
            q = c.Q[k]
            shared = shared_set(sets, [o for o in kp if o != k], need)
            text, pos, n = c.text(q)
            t2 = chat(a.tok, q["hop2"])
            r = dict(target=tname, question=k, shared_size=len(shared),
                     shared_heads=" ".join(cname(s) for s in shared if s[0] == "head"),
                     shared_neurons=sum(1 for s in shared if s[0] == "neuron"))
            if shared:
                ab = lambda s: (lambda n: replaced(a, s, means, list(range(n))))  # noqa: E731
                P0, H0 = answer_prob(a, text, q["forms"]), answer_prob(a, t2, q["forms"])
                d2 = rel_change(P0, answer_prob(a, text, q["forms"], ab(shared)))
                dh = rel_change(H0, answer_prob(a, t2, q["forms"], ab(shared)))
                c2_, ch_ = [], []
                for _ in range(cf["n_controls"]):
                    s = matched_random(a, shared, rng, exclude=shared)
                    c2_.append(rel_change(P0, answer_prob(a, text, q["forms"], ab(s))))
                    ch_.append(rel_change(H0, answer_prob(a, t2, q["forms"], ab(s))))
                p95 = float(np.quantile(c2_, 0.95))
                r.update(P_twohop=P0, P_hop2=H0, drop_twohop=d2, drop_hop2=dh, ctrl_twohop_p95=p95,
                         ctrl_twohop_median=float(np.median(c2_)), ctrl_hop2_median=float(np.median(ch_)),
                         ctrl_hop2_p95=float(np.quantile(ch_, 0.95)), pass_i=d2 > p95, pass_ii=dh < 0.5 * d2)
            else:
                r.update(pass_i=False, pass_ii=None)
            r["passes"] = bool(r["pass_i"]) and bool(r["pass_ii"])
            brows.append(r)
            log("C3b", tname, k, rnd({kk: vv for kk, vv in r.items() if kk != "shared_heads"}))
        write_csv(c.out / f"c3_loo_{tname}.csv", brows)
        shared_all = shared_set(sets, kp, math.ceil(npos / 2))
        loo_heads = sorted({parse(h) for r in brows for h in r["shared_heads"].split()})
        cnt = collections.Counter(s for k in kp for s in set(sets[k]))
        res = dict(shared_min_loo=need, shared_heads_any_loo=[cname(s) for s in loo_heads],
                   head_counts={cname(s): m for s, m in sorted(cnt.items()) if s[0] == "head"})
        bpath = ROOT / "001_broadcast_weights" / "results" / c.model_name / "a2_broadcast.json"
        if bpath.exists():
            sel = json.load(open(bpath))
            for kind, pops in sel.items():
                bh = {("head", l, h) for l, h in pops["J"]["heads"]}
                res[f"broadcast_{kind}"] = [cname(s) for s in sorted(bh)]
                res[f"overlap_loo_shared_{kind}"] = [cname(s) for s in sorted(bh & set(loo_heads))]
                res[f"overlap_any_carrier_{kind}"] = [cname(s) for s in sorted(bh & {s for k in kp for s in sets[k]})]
        drows = []
        for k in kb:
            r = dict(target=tname, question=k, passes_C2=c2[(k, tname)]["passes_C2"],
                     in_positive_shared=len(set(sets[k]) & set(shared_all)),
                     heads=" ".join(cname(s) for s in sets[k] if s[0] == "head"))
            for p in kp:
                obs = jaccard(sets[k], sets[p])
                null = null_jaccard(a, sets[k], sets[p], rng, cf["null_draws"])
                r[f"jaccard_{p}"] = obs
                r[f"null_mean_{p}"] = float(null.mean())
                r[f"p_{p}"] = float((1 + (null >= obs).sum()) / (1 + len(null)))
            drows.append(r)
            log("C3d", tname, k, rnd({kk: vv for kk, vv in r.items() if kk.startswith(("jacc", "in_", "pass"))}, 4))
        write_csv(c.out / f"c3_bystanders_{tname}.csv", drows)
        own = [str(c2[(k, tname)]["passes_C2"]) == "True" for k in kp]
        n_pass = sum(r["passes"] for r in brows)
        n_fail_i = sum(not r["pass_i"] for r in brows)
        rules = dict(shared=n_pass >= math.ceil(2 * npos / 3),
                     separate=n_fail_i >= math.ceil(npos / 2) and all(own),
                     no_carriers=sum(not x for x in own) > npos / 2)
        res.update(n_positives=npos, n_passing_i_and_ii=n_pass, n_failing_i=n_fail_i, own_sets_passing_C2=sum(own),
                   rules=rules, verdict=[k for k, x in rules.items() if x] or ["no rule met"])
        out[tname] = res
        log("C3 verdict", tname, res["verdict"], rnd({k: v for k, v in res.items() if k != "head_counts"}))
    json.dump(out, open(c.out / "c3.json", "w"), indent=1)


# ---- C4 --------------------------------------------------------------------------------------------

class Writes:
    """Each component's write to the residual at the 4,000 sampled passage positions (20 per passage, as in 001)."""

    def __init__(self, c: Ctx):
        a = c.arch
        s = json.load(open(ROOT / "001_broadcast_weights" / f"samples_{c.model_name}.json"))
        Z, N = {}, {}
        hs = []
        for l in range(a.n_layers):
            hs.append(a.head_layout(l)[0].register_forward_pre_hook(
                lambda _m, args, l=l: Z.setdefault(l, []).append(args[0][0, self._p].float())))
            hs.append(a.neuron_module(l).register_forward_pre_hook(
                lambda _m, args, l=l: N.setdefault(l, []).append(args[0][0, self._p].float())))
        try:
            with torch.no_grad():
                for p in s["passages"]:
                    self._p = torch.tensor(p["positions"], device=a.device)
                    a.model(input_ids=torch.tensor([p["ids"]], device=a.device))
        finally:
            for h in hs:
                h.remove()
        self.Z = {l: torch.cat(v) for l, v in Z.items()}             # [P, H*hd]
        self.N = {l: torch.cat(v) for l, v in N.items()}             # [P, n]
        self.Wo = {l: a.heads(l).Wo for l in range(a.n_layers)}     # [H, d, hd]
        self.Wd = {l: a.mlp(l).Wd for l in range(a.n_layers)}       # [d, n]
        self.a = a
        self.norm = {}
        for l in range(a.n_layers):
            H, d, hd = self.Wo[l].shape
            z = self.Z[l].reshape(-1, H, hd)
            for h in range(H):
                self.norm[("head", l, h)] = float((z[:, h] @ self.Wo[l][h].T).norm(dim=-1).mean())
            nn_ = self.N[l].abs().mean(0) * self.Wd[l].norm(dim=0)
            for i, x in enumerate(nn_.tolist()):
                self.norm[("neuron", l, i)] = x

    def layer_write(self, comps, l):
        H, d, hd = self.Wo[l].shape
        w = torch.zeros(self.Z[l].shape[0], d, device=self.Z[l].device)
        for kind, _, i in comps:
            if kind == "head":
                w += self.Z[l][:, i * hd:(i + 1) * hd] @ self.Wo[l][i].T
        ns = [i for kind, _, i in comps if kind == "neuron"]
        if ns:
            idx = torch.tensor(ns, device=w.device)
            w += self.N[l][:, idx] @ self.Wd[l][:, idx].T
        return w

    def subspaces(self, comps, layers, ks):
        """{k: {l: [d, k] orthonormal top-k right singular vectors of the summed writes at layers <= l}}."""
        by = collections.defaultdict(list)
        for x in comps:
            by[x[1]].append(x)
        out = {k: {} for k in ks}
        cum = None
        for l in range(max(layers) + 1):
            w = self.layer_write(by.get(l, []), l)
            cum = w if cum is None else cum + w
            if l in layers:
                ev, V = torch.linalg.eigh(cum.T @ cum)
                for k in ks:
                    out[k][l] = V[:, -k:].flip(-1).contiguous()
        return out

    def matched(self, comps, rng, exclude, n_heads_near=4, n_neurons_near=50):
        """Random components matched in layer, type and mean write norm (one of the nearest in log norm)."""
        ex = set(exclude)
        out = []
        for x in comps:
            kind, l, _ = x
            pool = [y for y in self.norm if y[0] == kind and y[1] == l and y not in ex and y not in out]
            lx = math.log(self.norm[x] + 1e-12)
            pool.sort(key=lambda y: abs(math.log(self.norm[y] + 1e-12) - lx))
            out.append(rng.choice(pool[:n_heads_near if kind == "head" else n_neurons_near]))
        return out


def stage_c4(c: Ctx):
    from wsb.bridges import ablate_fn, answer_prob, drop, remove_words, with_edits
    from wsb.fit import kl
    a, cf = c.arch, c.cfg["c4"]
    c3 = json.load(open(c.out / "c3.json"))
    kp, _ = c.kept()
    targets = [t for t in c.cfg["c2"]["targets"] if "shared" in c3[t]["verdict"] or c.cfg.get("dev_force_c4")]
    if not targets:
        log("C4 not run: C3 found no shared mechanism for either target")
        return
    W = Writes(c)
    wiki, wiki_clean = c.wiki()
    ks = cf["k"]
    rows = []

    def project(S, layers, pos):
        return [(l, pos, ablate_fn(S[l].T)) for l in layers]

    @torch.no_grad()
    def wiki_kl(edits):
        with with_edits(a, edits)(None):
            tot = 0.0
            for i in range(0, len(wiki), 10):
                lp = a.model(input_ids=wiki[i:i + 10]).logits.float().log_softmax(-1)
                tot += float(kl(wiki_clean[i:i + 10], lp)) * len(wiki[i:i + 10]) / len(wiki)
        return tot

    for tname in targets:
        rng = random.Random(c.cfg["seed"] + 4)
        sets = {k: [parse(s) for s in v["components"]] for k, v in json.load(open(c.out / f"carriers_{tname}.json")).items()}
        jobs = [(k, c.Q[k], shared_set(sets, [o for o in kp if o != k], math.ceil((len(kp) - 1) / 2))) for k in kp]
        allshared = shared_set(sets, kp, math.ceil(len(kp) / 2))
        jobs += [(k, q, allshared) for k, q in c.R.items()]
        for k, q, S in jobs:
            win = c.window(q)
            text, pos, n = c.text(q)
            t2, pos2, _ = c.text(q, q["hop2"])
            P0, H0 = answer_prob(a, text, q["forms"]), answer_prob(a, t2, q["forms"])
            lens = drop(P0, answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], win, pos))))
            r0 = dict(target=tname, question=k, role=q["role"], window=f"{win[0]}-{win[-1]}", set_size=len(S),
                      P_twohop=P0, P_hop2=H0, lens_drop=lens)
            if not S:
                rows.append(dict(r0, note="empty shared set"))
                continue
            Sk = W.subspaces(S, win, ks)
            ctrl_m = [W.subspaces(W.matched(S, rng, S), win, ks) for _ in range(cf["n_controls"])]
            for kk in ks:
                ctrl_r = [{l: torch.linalg.qr(torch.randn(a.d, kk, generator=torch.Generator().manual_seed(
                    c.cfg["seed"] + 1000 * j + l)).to(a.device))[0] for l in win} for j in range(cf["n_controls"])]

                def evaluate(sub):
                    d2 = drop(P0, answer_prob(a, text, q["forms"], with_edits(a, project(sub, win, pos))))
                    dh = drop(H0, answer_prob(a, t2, q["forms"], with_edits(a, project(sub, win, pos2))))
                    return d2, dh, wiki_kl(project(sub, win, list(range(wiki.shape[1]))))
                d2, dh, kw = evaluate(Sk[kk])
                cm = [evaluate(x[kk]) for x in ctrl_m]
                cr = [evaluate(x) for x in ctrl_r]
                r = dict(r0, k=kk, drop_twohop=d2, drop_hop2=dh, wiki_kl=kw,
                         matched_p95=float(np.quantile([x[0] for x in cm], 0.95)),
                         matched_hop2_median=float(np.median([x[1] for x in cm])),
                         matched_kl_median=float(np.median([x[2] for x in cm])),
                         random_p95=float(np.quantile([x[0] for x in cr], 0.95)),
                         random_hop2_median=float(np.median([x[1] for x in cr])),
                         random_kl_median=float(np.median([x[2] for x in cr])))
                r["reaches"] = (d2 > r["matched_p95"] and d2 > r["random_p95"] and d2 >= lens + 0.10
                                and kw <= r["matched_kl_median"])
                rows.append(r)
                log("C4", tname, k, kk, rnd(r))
                write_csv(c.out / "c4.csv", rows)
    verdict = {}
    for tname in targets:
        for kk in ks:
            rr = [r for r in rows if r["target"] == tname and r["role"] == "reach" and r.get("k") == kk]
            nreach = sum(bool(r["reaches"]) for r in rr)
            verdict[f"{tname}_k{kk}"] = dict(n_reach=nreach, of=len(c.R), reaches_past_lens=nreach >= 3)
    json.dump(verdict, open(c.out / "c4.json", "w"), indent=1)
    log("C4 verdict", verdict)


# ---- summary ---------------------------------------------------------------------------------------

def _f(x, n=3):
    if x in (None, ""):
        return "–"
    try:
        return f"{float(x):.{n}f}"
    except ValueError:
        return str(x)


def _table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def stage_summary(c: Ctx):
    o = c.out
    rd = lambda name: list(csv.DictReader(open(o / name))) if (o / name).exists() else []  # noqa: E731
    md = [f"# Experiment 002 on {c.model_name}: tables", "",
          "Generated by `run.py --stages summary` from the CSVs in this folder.", ""]
    c0 = rd(f"c0_{c.dtype}.csv")
    md += ["## C0: reproduction (" + c.dtype + ")", "", _table(
        ["question", "role", "P_base (saved)", "window", "L*", "window drop", "like-for-like needed-early (saved)", "pass"],
        [[r["question"], r["role"], f"{_f(r['P_base'])} ({_f(r['P_base_saved'])})",
          r["window"] + (" (fallback)" if r["window_fallback"] == "True" else ""), r["L_star"], _f(r["window_drop"]),
          f"{_f(r['needed_early_like_for_like'])} ({_f(r['needed_early_saved'])})", r["pass"]] for r in c0]), ""]
    c1 = rd("c1.csv")
    md += ["## C1: fitted bridge direction u at L*", "", _table(
        ["question", "role", "L*", "cos(u,v)", "drop u", "drop v", "bridge in top 10", "abs cos with answer lens / W_U",
         "runs agree", "label", "answer dir", "u top-10 readout"],
        [[r["question"], r["role"], r["L_star"], _f(r["cos_u_v"]), _f(r["drop_u"]), _f(r["drop_v"]), r["bridge_in_top10"],
          f"{_f(r['cos_u_answer_lens'])} / {_f(r['cos_u_answer_WU'])}", _f(r["runs_mean_abs_cos"]), r["label"],
          r["answer_direction"], r["top10"].replace("|", "/")] for r in c1]), ""]
    runs = rd("c1_runs.csv")
    if runs:
        md += ["Per run (final objective in float32):", "", _table(
            ["question", "run", "start", "log P", "KL prompt", "KL wiki", "cos(u_run, v)"],
            [[r["question"], r["run"], r["start"], _f(r["log_p"], 2), _f(r["kl_prompt"], 4), _f(r["kl_wiki"], 4),
              _f(r["cos_v"])] for r in runs]), ""]
    h = rd("c1h.csv")
    md += ["## C1h: held-out paraphrases", "", _table(
        ["question", "#", "said", "P_base", "kept", "drop u", "drop v"],
        [[r["question"], r["paraphrase"], r["said"].replace("|", "/"), _f(r["P_base"]), r["kept"], _f(r.get("drop_u")),
          _f(r.get("drop_v"))] for r in h]), ""]
    c2 = rd("c2.csv")
    md += ["## C2: carriers of one bridge (mean-ablation; zero-ablation alongside)", "", _table(
        ["question", "target", "T drop (ctrl p95)", "P drop (ctrl p95)", "zero: T drop (p95)", "zero: P drop (p95)", "passes",
         "amplify share (neurons)", "neurons at last pos", "softmax relay share", "carrier heads", "neuron layers"],
        [[r["question"], r["target"], f"{_f(r['mean_T_drop'])} ({_f(r['mean_ctrl_T_p95'])})",
          f"{_f(r['mean_P_drop'])} ({_f(r['mean_ctrl_P_p95'])})", f"{_f(r['zero_T_drop'])} ({_f(r['zero_ctrl_T_p95'])})",
          f"{_f(r['zero_P_drop'])} ({_f(r['zero_ctrl_P_p95'])})", r["passes_C2"], _f(r["amplify_share"]),
          _f(r["neurons_at_last_share"]), _f(r["softmax_heads_relay_share"]), r["carrier_heads"], r["neuron_layers"]]
         for r in c2]), ""]
    hh = rd("c2_heads.csv")
    md += ["Carrier heads (relay share: part of the head's attribution from other source positions; softmax only):", "",
           _table(["question", "target", "head", "kind", "attr", "at last pos", "relay share"],
                  [[r["question"], r["target"], r["head"], r["kind"], _f(r["attr"]), _f(r["attr_at_last"]),
                    _f(r["relay_share"])] for r in hh]), ""]
    g = rd("c2g.csv")
    md += ["## C2g: in-context gain of the next MLP, and u's share in its top-10 right singular vectors", "", _table(
        ["question", "layer", "gain u", "gain v", "same-kind max", "noise max", "random p05–p95", "SVD share u",
         "SVD share v", "random median / p95"],
        [[r["question"], r["layer"] + (" (L*)" if r["is_L_star"] == "True" else ""), _f(r["gain_u"]), _f(r["gain_v"]),
          _f(r["same_kind_max"]), _f(r["noise_max"]), f"{_f(r['random_p05'])}–{_f(r['random_p95'])}",
          _f(r["svd_share_u"], 4), _f(r["svd_share_v"], 4),
          f"{_f(r['svd_share_random_median'], 4)} / {_f(r['svd_share_random_p95'], 4)}"] for r in g]), ""]
    if (o / "c3.json").exists():
        c3 = json.load(open(o / "c3.json"))
        for t in c3:
            ov = rd(f"c3_overlap_{t}.csv")
            md += [f"## C3 ({t} target)", "", "Overlap of carrier sets (Jaccard; null = relabel within layer and type):",
                   "", _table(["a", "b", "all (null mean, p)", "heads (null mean, p)", "neurons (null mean, p)", "shared"],
                              [[r["a"], r["b"], f"{_f(r['all_jaccard'])} ({_f(r['all_null_mean'])}, {_f(r['all_p'])})",
                                f"{_f(r['heads_jaccard'])} ({_f(r['heads_null_mean'])}, {_f(r['heads_p'])})",
                                f"{_f(r['neurons_jaccard'])} ({_f(r['neurons_null_mean'])}, {_f(r['neurons_p'])})",
                                r["all_shared"]] for r in ov]), ""]
            lo = rd(f"c3_loo_{t}.csv")
            md += ["Leave one out:", "", _table(
                ["question", "shared set (heads)", "two-hop drop (ctrl p95)", "hop-2 drop (ctrl median)", "(i)", "(ii)", "passes"],
                [[r["question"], f"{r['shared_size']} ({r['shared_heads'] or '–'})",
                  f"{_f(r.get('drop_twohop'))} ({_f(r.get('ctrl_twohop_p95'))})",
                  f"{_f(r.get('drop_hop2'))} ({_f(r.get('ctrl_hop2_median'))})", r["pass_i"], r["pass_ii"], r["passes"]]
                 for r in lo]), ""]
            by = rd(f"c3_bystanders_{t}.csv")
            md += ["Bystanders:", "", _table(
                ["question", "passes C2", "components in the positives' shared set", "heads",
                 "Jaccard with each positive (p)"],
                [[r["question"], r["passes_C2"], r["in_positive_shared"], r["heads"],
                  ", ".join(f"{p} {_f(r['jaccard_' + p])} ({_f(r['p_' + p])})" for p in c.kept()[0])] for r in by]), ""]
            res = c3[t]
            md += [f"Overlap with experiment 001's broadcast heads: " + "; ".join(
                f"{k}: {v}" for k, v in res.items() if k.startswith(("broadcast_", "overlap_"))), "",
                f"**Verdict ({t}):** {', '.join(res['verdict'])}. Rules: {res['rules']}. "
                f"Passing (i) and (ii): {res['n_passing_i_and_ii']} of {res['n_positives']}; failing (i): "
                f"{res['n_failing_i']}; own sets passing C2: {res['own_sets_passing_C2']}.", ""]
    c4 = rd("c4.csv")
    if c4:
        md += ["## C4: readout from the shared components", "", _table(
            ["target", "question", "role", "k", "two-hop drop", "matched p95", "random p95", "lens drop", "hop-2 drop",
             "wiki KL (matched median)", "reaches"],
            [[r["target"], r["question"], r["role"], r.get("k", "–"), _f(r.get("drop_twohop")), _f(r.get("matched_p95")),
              _f(r.get("random_p95")), _f(r["lens_drop"]), _f(r.get("drop_hop2")),
              f"{_f(r.get('wiki_kl'))} ({_f(r.get('matched_kl_median'))})", r.get("reaches", "–")] for r in c4]), ""]
        if (o / "c4.json").exists():
            md += [f"**C4 verdict:** {json.load(open(o / 'c4.json'))}", ""]
    (o / "tables.md").write_text("\n".join(md))
    log("wrote", o / "tables.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--stages", nargs="+", required=True)
    ap.add_argument("--dev-force-c4", action="store_true", help="pipeline tests only")
    ap.add_argument("--dev-steps", type=int, default=None, help="pipeline tests only: override C1 steps")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    c = Ctx(args.model or cfg["model"], args.dtype)
    if args.dev_steps is not None:
        log("DEV: C1 steps overridden to", args.dev_steps)
        c.cfg["c1"]["steps"] = args.dev_steps
    if args.dev_force_c4:
        log("DEV: C4 runs whatever C3 found")
        c.cfg["dev_force_c4"] = True
    for s in args.stages:
        log("stage", s)
        t0 = time.time()
        r = globals()[f"stage_{s}"](c)
        log("stage", s, f"done in {time.time() - t0:.0f}s")
        if s == "c0" and r is False and c.model_name != "gpt2":
            log("STOP: fewer than", cfg["c0"]["min_positives"], "positives reproduce")
            sys.exit(2)
    log("DONE")


if __name__ == "__main__":
    main()
