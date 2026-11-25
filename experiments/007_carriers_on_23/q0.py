"""Experiment 007, Q0: screen the 23 questions (forward passes only), and reproduce two of experiment 006's numbers.

  python q0.py --reference-kernel --stages screen repro     (results/<model>/q0.json, q0.csv, q0_repro.json)
The windows follow consulted-bridges' scorecard (pete-finesse/consulted-bridges @ 3ef72b3c03b389254a37d5aec7d77d315ad6ab1e,
src/consulted_bridges/scorecard.py: windows, bridge onset, sustained answer onset; interventions.py: ablate_excl as
unique_part). Prompts, layers and helpers are experiment 005's (its run.py is imported).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def dev_questions():
    """GPT-2 stand-ins (pipeline test only)."""
    caps = {w: [w] for w in [" Paris", " Rome", " Madrid", " Moscow", " Tokyo", " Cairo", " Berlin", " Athens"]}
    def q(key, user, bridge, ans, clue, same_kind, swaps):
        return key, dict(key=key, user=user, bridge=[bridge], answer=ans, forms=[ans], answer_dirs=[ans.strip()],
                         hop2=f"The capital of {bridge} is the city of", check="The capital of {} is the city of",
                         q_start="The", same_kind=same_kind, swaps=swaps, clue=clue, cands=caps,
                         saved_jpp=dict(P_base=None, bridge_onset=2, answer_onset=9))
    return dict([q("france", "The capital of the country where the Eiffel Tower is located is the city of", "France",
                   " Paris", "Eiffel Tower", ["Spain", "Italy"], ["Japan", "Egypt", "Russia"]),
                 q("greece", "The capital of the country where the Acropolis is located is the city of", "Greece",
                   " Athens", "Acropolis", ["Italy", "Spain"], ["Japan", "Egypt"])])


class Ctx7:
    def __init__(self, model):
        self.cfg = yaml.safe_load(open(HERE / "config.yaml"))
        self.R = load_module(ROOT / "005_forwarding_controls" / "run.py", "run005")
        self.c5 = self.R.Ctx(model)
        self.a = self.c5.arch
        self.dev = self.c5.dev
        self.model_name = model
        self.out = HERE / "results" / model
        self.out.mkdir(parents=True, exist_ok=True)
        if self.dev:
            self.Q = dev_questions()
            self.bf_template = "The name {} starts with the letter"
        else:
            from wsb.questions import QUESTIONS
            from wsb.questions23 import NEW, OLD, SELECTED
            self.Q = {}
            c5cfg = self.c5.cfg
            for k in SELECTED:
                if k in NEW:
                    q = dict(NEW[k], cands=self.R.LETTERS)
                else:
                    o = QUESTIONS[OLD[k]]
                    q = dict(key=k, user=o["user"], bridge=o["bridge"], answer=o["forms"][0], forms=o["forms"],
                             answer_dirs=o["answer_dirs"], hop2=o["hop2"],
                             check="What letter does the word {} start with? Answer with one letter.",
                             q_start=o["q_start"], same_kind=o["same_kind"], swaps=[], clue=c5cfg["clue"][OLD[k]]
                             if OLD[k] in c5cfg["clue"] else {"gates": "Bill Gates"}[OLD[k]], cands=self.R.LETTERS,
                             saved_jpp=None, saved_card4=dict(bridge_onset=o["bridge_onset"], answer_onset=o["answer_onset"]))
                self.Q[k] = q
            self.bf_template = self.cfg["q0"]["bridge_free"]["template"]


# ---- the scorecard's windows and onsets (copied) -----------------------------------------------------

def unique_part(D, E):
    """Rows of D [k, d] with the span of E [m, d] projected out, renormalised (consulted-bridges interventions.py)."""
    Q, _ = torch.linalg.qr(E.T)
    R = D - (D @ Q) @ Q.T
    return R / R.norm(dim=-1, keepdim=True)


def excl_edits(c, answer_dirs, bridge, layers, pos):
    """One ablate_excl edit per answer direction word: its own part, minus the bridge's span, removed."""
    from wsb.bridges import ablate_fn, word_dirs
    out = []
    for l in layers:
        B = word_dirs(c.a, bridge, l)
        for w in answer_dirs:
            out.append((l, pos, ablate_fn(unique_part(word_dirs(c.a, [w], l), B))))
    return out


@torch.no_grad()
def scorecard_onsets(c, q, text, pos):
    from wsb.bridges import answer_prob, drop, remove_words, windows, with_edits
    a = c.a
    wins = windows(a.n_layers)
    base = answer_prob(a, text, q["forms"])
    pb = [drop(base, answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], w, pos)))) for w in wins]
    pa = [drop(base, answer_prob(a, text, q["forms"], with_edits(a, excl_edits(c, q["answer_dirs"], q["bridge"], w, pos))))
          for w in wins]
    oi = next((i for i in range(len(pa)) if all(d >= 0.5 for d in pa[i:])), None)
    onset = wins[oi][0] if oi is not None else None
    bon = next((wins[i][0] for i, d in enumerate(pb) if d >= 0.5), None)
    return dict(P_base=base, bridge_onset=bon, answer_onset=onset, bridge_profile=pb, answer_profile=pa,
                windows=[[w[0], w[-1]] for w in wins])


# ---- stages -----------------------------------------------------------------------------------------

def stage_screen(c: Ctx7):
    from wsb.bridges import answer_prob, chat, drop, positions_from, remove_words, single_token, with_edits
    R, c5, a, cf = c.R, c.c5, c.a, c.cfg["q0"]
    rows, out = [], {}
    for k, q in c.Q.items():
        t0 = time.time()
        text = chat(a.tok, q["user"])
        pos = positions_from(a.tok, text, q["q_start"])
        sc = scorecard_onsets(c, q, text, pos)
        src = cf["window"]["source"]
        saved = q.get("saved_jpp") or q.get("saved_card4")
        bon, aon = (sc["bridge_onset"], sc["answer_onset"]) if src == "measured" or saved is None else \
            (saved["bridge_onset"], saved["answer_onset"])
        window = list(range(bon, aon)) if bon is not None and aon is not None and bon < aon else []
        if c.dev and not window:                      # pipeline test: exercise the later steps
            window = list(range(saved["bridge_onset"], saved["answer_onset"]))
        orig = next(cd for cd, forms in q["cands"].items() if q["forms"][0] in forms)
        # need under this repository's lens (002's C0): removing the bridge's lens directions over the window
        need = drop(sc["P_base"], answer_prob(a, text, q["forms"], with_edits(a, remove_words(a, q["bridge"], window, pos)))) \
            if window else None
        pr = R.Prompt(c5, k, "main", q["user"], q["clue"], window or [0], q["cands"], orig, a.n_layers - 2, 0)
        ml = R.measured_layers(c5, pr)
        # partners: same-kind controls, then swap words
        partners, screened = [], []
        for w in list(dict.fromkeys(q["same_kind"] + q["swaps"])):
            if len(partners) == cf["partners"]["n"]:
                break
            st = single_token(a.tok, w)
            exp, pe = R.top_answer(c5, q["cands"], q["check"].format(w))
            letter_ok = c.dev or w[0].upper() != q["bridge"][0][0].upper()
            keep = st and letter_ok and exp != orig and (pe >= 0.5 or c.dev)
            screened.append(dict(partner=w, single_token=st, expected=exp, P=pe, kept=keep))
            if keep:
                partners.append([w, exp])
        # dose profiles: the first kept partner's swap, at every clue position and at the clue's last token alone
        dose = None
        if partners and window:
            prd = R.Prompt(c5, k, "main", q["user"], q["clue"], window, q["cands"], orig, ml["L_read"], ml["L_early"] or 0)
            def coef_of(pos_):
                a_dirs = {l: R.unit(R.lens_mean(c5, q["bridge"][0], l)) for l in window}
                b_dirs = {l: R.unit(R.lens_mean(c5, partners[0][0], l)) for l in window}
                store = {}
                t = prd.first_tok(orig)
                R.run_rows(c5, prd, 1, R.swap_hooks(a, window, pos_, a_dirs, b_dirs, store), t, t)
                return {l: (store[l] * float((b_dirs[l] - a_dirs[l]).norm())).tolist() for l in window}
            dose = dict(clue_positions=prd.clue, all=coef_of(prd.clue), last=coef_of([prd.clue[-1]]))
        # bridge-free prompt
        bf_user = c.bf_template.format(q["clue"])
        bf_text = chat(a.tok, bf_user)
        bf_ans, bf_p = R.top_answer(c5, q["cands"] if c.dev else R.LETTERS, bf_user)
        bf_drop = None
        if window:
            allpos = list(range(len(a.tok(bf_text, add_special_tokens=False)["input_ids"])))
            forms = (q["cands"] if c.dev else R.LETTERS)[bf_ans]
            bf_drop = drop(bf_p, answer_prob(a, bf_text, forms, with_edits(a, remove_words(a, q["bridge"], window, allpos))))
        bf_keep = bf_drop is not None and bf_drop < 0.1 and (bf_p >= 0.5 or c.dev)
        bf_counted = bf_keep and k != "V_LU_berklee"          # Berklee's answer is also its bridge's letter
        reasons = []
        if sc["P_base"] < 0.5:
            reasons.append(f"baseline P {sc['P_base']:.2f} < 0.5")
        if len(window) < 2:
            reasons.append(f"window has {len(window)} layers")
        if len(partners) < 2:
            reasons.append(f"{len(partners)} partners kept")
        S_units = [u for u in c.cfg["S"]["units"]]
        lo = min(window) if window else a.n_layers
        in_range = [u for u in S_units if lo <= int(u[1:].split(".")[0]) <= ml["L_read"] - 1]
        if len(in_range) < c.cfg["S"]["min_in_range"] and not c.dev:
            reasons.append(f"{len(in_range)} of S's 10 units in range")
        res = dict(question=k, new=k.startswith("V_") or c.dev, P_base=sc["P_base"],
                   bridge_onset=sc["bridge_onset"], answer_onset=sc["answer_onset"],
                   saved_bridge_onset=(saved or {}).get("bridge_onset"), saved_answer_onset=(saved or {}).get("answer_onset"),
                   window_source=src, window=f"{window[0]}-{window[-1]}" if window else "", need=need,
                   saved_need=(saved or {}).get("needed_early"), L_read=ml["L_read"],
                   L_early=ml["L_early"], measured_onset=ml["onset"], partners=" ".join(f"{w}:{e}" for w, e in partners),
                   n_partners=len(partners), bridge_free=bf_user, bf_answer=bf_ans, bf_P=bf_p, bf_drop=bf_drop,
                   bf_kept=bf_keep, bf_counted=bf_counted, units_in_range=len(in_range), usable=not reasons, reasons="; ".join(reasons), seconds=time.time() - t0)
        rows.append(res)
        out[k] = dict(res, partners=partners, partner_screen=screened, scorecard=sc, onset_ranks=ml["ranks"], dose=dose,
                      window_layers=window)
        log("Q0", k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in res.items()
                      if kk in ("P_base", "window", "need", "L_read", "L_early", "partners", "bf_kept", "usable", "reasons")})
        json.dump(out, open(c.out / "q0.json", "w"), indent=1, default=str)
    with open(c.out / "q0.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    new = [r for r in rows if r["new"]]
    funnel = dict(total=len(rows), new=len(new), usable_new=sum(r["usable"] for r in new),
                  usable_all=sum(r["usable"] for r in rows))
    out["_funnel"] = funnel
    json.dump(out, open(c.out / "q0.json", "w"), indent=1, default=str)
    log("Q0 funnel", funnel)


def stage_repro(c: Ctx7):
    """Experiment 006's S necessity on two test prompts (B3, test directions), recomputed here."""
    sys.path.insert(0, str(ROOT / "006_general_channel"))
    PB = load_module(ROOT / "006_general_channel" / "part_b.py", "part_b006")
    b = PB.B(c.model_name)
    r2 = json.load(open(ROOT / "006_general_channel" / "results" / c.model_name / "part_b2.json"))
    r3 = json.load(open(ROOT / "006_general_channel" / "results" / c.model_name / "part_b3.json"))
    S = [PB.parse_u(u) for u in r2["sets"]["10"]]
    out = {}
    for name in (["colosseum", "mozart"] if not b.dev else b.halves["test"][:1]):
        units = b.units(b.prompt(name)["pr"])
        Sn = [u for u in S if u in units]
        f = b.directions("test", name)["out_kind"]
        rows = list(range(b.n_dir))
        T0 = b.batched(name, f, rows)
        nec = b.nec_many(name, f, rows, [Sn], T0)[0]
        out[name] = dict(necessity=nec, necessity_006=r3[name]["necessity"], diff=abs(nec - r3[name]["necessity"]))
        log("repro", name, out[name])
    out["passes"] = all(v["diff"] <= 0.02 for v in out.values() if isinstance(v, dict))
    json.dump(out, open(c.out / "q0_repro.json", "w"), indent=1)


def main():
    if "--reference-kernel" in sys.argv:
        sys.modules["fla"] = None
        sys.argv.remove("--reference-kernel")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--stages", nargs="+", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))
    model = args.model or cfg["model"]
    if "screen" in args.stages:
        c = Ctx7(model)
        stage_screen(c)
    if "repro" in args.stages:
        c = c if "screen" in args.stages else type("C", (), dict(model_name=model, out=HERE / "results" / model))()
        c.out.mkdir(parents=True, exist_ok=True)
        stage_repro(c)
    log("DONE")


if __name__ == "__main__":
    main()
