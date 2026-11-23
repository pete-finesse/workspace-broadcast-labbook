# Experiment 005 on Qwen3.5-4B: what is forwarded from the clue, and is it forwarded unasked?

All tables: `tables.md`. Runs: `v*_runs_*.csv`. Raw Δh (git-ignored): `raw_v*_*.pt`. Logs: `../../logs/`.
Forward passes only, reference kernel, A100. About 0.3 GPU hours.

## Results in brief

- **Q1, what is moved from the clue to the answer region.** V1's class per question, which must be the
  same at L_read and L_early:
  - **specific: hockey.**
  - **kind-selective: York and Mozart.** Other cities' lens directions travel as well as the partner's, or
    better.
  - **unstable: spider and Colosseum.** Spider is specific at L_read 27, but at L_early 14 nothing has
    arrived yet for any family. Colosseum is kind-selective at L_read 29 and specific at L_early 28.

  Counts: specific 1, kind-selective 2, unstable 2. No question is lens-general or indiscriminate.
- **Non-lens directions travel far less than lens directions in every question.** Random isotropic,
  random lens-space and on-manifold directions all reach the answer region at about 1.5–10× less than
  lens-word pairs at the same dose, even though each is read along its whole injected direction. So the forwarding
  is not plumbing that copies anything. It prefers lens-readable, word-like content.
- **Natural prompts carry partner-specific content to the answer region** (descriptive). In the natural
  matrices the diagonal stands out: permutation p = 0.042 (spider), 0.001 (hockey), 0.008 (York),
  0.001 (Colosseum); Mozart has only 2 prompts.
- **Q2, forwarded unasked.**
  - All three bridge-free prompts (Colosseum, Mozart, York University) evoke their bridge at the clue.
  - The bridge is weakly present in the answer region (see the odd answer below).
  - None is "forwarded" by the rule. Swapped content still reaches the answer region, but at 26–35% of
    the main question's per-dose value, and the rule needs 50%.
  - Each bridge is "evoked, present, not forwarded", which is neither of the two named labels, so the
    overall Q2 label is **mixed**.
- **V3, York across questions** (descriptive). Per unit of dose at L29, the swap moves 7.2 in the letter
  question, 5.6 in the province question, 3.3 in the country question, and 2.6 in the bridge-free prompt.
  The bridge-free value is inside the non-lens controls' range (p95 3.2). The country question needs the
  bridge but no partner changes its answer, and it still forwards about half as much as the letter
  question.
- **Reading.** Forwarding of the bridge's content to the answer region is real and prefers lens-readable
  content. It is strongest when the question needs the bridge, weaker when the bridge is needed but the
  answer doesn't depend on which one it is (York country), and weakest when the bridge isn't needed.
  Several questions forward other words of the bridge's kind as well as the partner. That is closer to
  lookup (fetch "a city") than to a broadcast that moves everything, but the classes are mixed across
  questions.

## Reproduction

Two of experiment 004's swaps reproduce their W0 ΔC: York Ottawa 3.3092 vs 3.3092, and Colosseum France
5.6959 vs 5.6959 (relative difference ≤ 1.2e-7).

## V1

Value = the mean over the readout offsets −8, −5 and −1 of ⟨Δh, t⊥⟩. t is the target's unit lens vector
(the control's own direction for non-lens families), with the answer span projected out. Each family has
150 values (50 directions × 3 swaps' doses).

| question | layer | swap | same-kind med / p95 | out-of-kind med / p95 | random iso med / p95 | random lens med / p95 | on-manifold med / p95 | class |
|---|---|---|---|---|---|---|---|---|
| spider | L_read 27 | 1.69 | 0.64 / 1.62 | 0.42 / 0.69 | 0.10 / 0.17 | 0.24 / 0.40 | 0.10 / 0.44 | specific |
| spider | L_early 14 | −0.01 | −0.01 / 0.00 | −0.01 / −0.00 | −0.01 / −0.00 | −0.01 / −0.00 | −0.02 / 0.00 | indiscriminate |
| hockey | L_read 27 | 1.15 | 0.34 / 0.62 | 0.25 / 0.57 | 0.06 / 0.09 | 0.17 / 0.23 | 0.06 / 0.16 | specific |
| hockey | L_early 24 | 1.28 | 0.38 / 0.73 | 0.31 / 0.55 | 0.08 / 0.10 | 0.19 / 0.26 | 0.08 / 0.18 | specific |
| york | L_read 29 | 2.39 | 2.99 / 6.75 | 1.04 / 1.70 | 0.29 / 0.49 | 0.65 / 1.01 | 0.27 / 0.76 | kind-selective |
| york | L_early 18 | 0.15 | 0.15 / 0.49 | 0.08 / 0.14 | 0.04 / 0.06 | 0.10 / 0.16 | 0.02 / 0.07 | kind-selective |
| colosseum | L_read 29 | 4.40 | 1.74 / 5.16 | 0.44 / 0.75 | 0.08 / 0.11 | 0.29 / 0.37 | 0.11 / 0.30 | kind-selective |
| colosseum | L_early 28 | 3.78 | 1.16 / 3.59 | 0.38 / 0.58 | 0.07 / 0.10 | 0.26 / 0.34 | 0.09 / 0.23 | specific |
| mozart | L_read 28 | 1.63 | 1.92 / 4.18 | 0.72 / 1.45 | 0.17 / 0.29 | 0.32 / 0.74 | 0.16 / 0.58 | kind-selective |
| mozart | L_early 27 | 1.33 | 1.73 / 3.55 | 0.67 / 1.28 | 0.17 / 0.29 | 0.32 / 0.63 | 0.16 / 0.59 | kind-selective |

**Odd answers.**
- **Spider at L_early 14.** It is the last layer where the answer's lens rank is still ≥ 1000. Nothing has
  reached the readout positions by then for any family: every value is within ±0.02. "Indiscriminate"
  there is the rule's default for "no signal", not evidence of plumbing. That one layer makes spider
  unstable.
- **Colosseum** changes class over a single layer (L28 → L29). The swap is above the same-kind p95 at L28
  (3.78 vs 3.59) and below it at L29 (4.40 vs 5.16).

**Like-for-like comparison (outside the rules).** The rules read lens pairs along the target only and
non-lens directions along their whole direction. Reading lens pairs along their whole injected direction
too (ΔC along d = unit(t − s), which includes removing the bridge):

| question | L_read: swap / same-kind med / p95 / out-of-kind med | non-lens p95 (iso, lens, manifold) |
|---|---|---|
| spider | 2.53 / 0.77 / 1.61 / 0.60 | 0.17, 0.40, 0.44 |
| hockey | 1.88 / 0.50 / 0.97 / 0.36 | 0.09, 0.23, 0.16 |
| york | 8.51 / 4.06 / 6.93 / 1.39 | 0.49, 1.01, 0.76 |
| colosseum | 11.74 / 2.23 / 5.74 / 0.58 | 0.11, 0.37, 0.30 |
| mozart | 3.73 / 2.37 / 4.66 / 0.86 | 0.29, 0.74, 0.58 |

Read this way, the swap is above the same-kind p95 in four of five questions (not Mozart). The swap
removes more bridge content (the −source part: spider 1.41 vs a same-kind median of 0.34; Colosseum 6.15
vs 0.63). Lens pairs of any kind travel about 1.5–10× more than non-lens directions.

**Profiles** (`tables.md`):
- **Number questions.** Content arrives late. Spider's swap value is 0.29 at L20, where experiment 004
  read, and rises to 1.67 at L27; hockey rises from 0.22 at L20 to 1.21 at L24. It arrives in the last
  layers before the measured onset (28), which fits late lookup.
- **Letter questions.** Content starts at L17–19 and grows to the readout layer.

**Doses.** The swap's injected norm is largest at the first window layer and falls quickly (spider
2.2 → 0.3 by L12; Colosseum 0.64 → 0.13). Each control got exactly the swap's signed dose per layer and
position.

**Controls' answer flips** (max |ΔLD| by family, L_read):

| question | swap ΔLD | same-kind | out-of-kind | random iso | random lens | on-manifold |
|---|---|---|---|---|---|---|
| spider | 6.5, 5.8, 7.6 | 5.3 | 5.3 | 1.7 | 4.1 | 2.4 |
| hockey | 1.7, 1.6, 7.2 | 1.5 | 2.7 | 0.5 | 1.0 | 0.6 |
| york | 9.8, 14.1, 11.5 | 13.9 | 8.3 | 2.6 | 6.6 | 4.3 |
| colosseum | 16.1, 15.6, 9.9 | 6.5 | 1.7 | 0.7 | 1.7 | 1.0 |
| mozart | 7.3, 8.2, 10.7 | 12.3 | 7.7 | 3.6 | 7.8 | 5.1 |

**Natural matrices** (rows: 003's kept natural prompts; columns: the partners' t⊥ at L_read). The
diagonal minus the off-diagonal mean, with its permutation p:

| question | diagonal − off-diagonal | p (permutations) |
|---|---|---|
| spider | 2.31 | 0.042 (24) |
| hockey | 3.00 | 0.001 (720) |
| york | 3.18 | 0.008 (120) |
| colosseum | 6.04 | 0.001 (720) |
| mozart | 2.35 | 0.500 (2) |

## V2: bridge-free prompts

York's screening prompt "What letter does the name York University start with?" passes: P(Y) 1.00, and
removing the bridge's direction drops it by 0.00. So it was used, and York is in the overall label. One
clue in York's matrix was replaced, because Ithaca is not a single token: Rice (Houston) replaced Cornell.

| bridge | evoked at the clue (layer; real bridge's rank, real clue vs others) | present in the answer region (the real bridge's ranks at −8, −5, −1, at L_read) | per-dose swap / main question, L_read | per-dose, L_early | non-lens p95 (L_read) | label |
|---|---|---|---|---|---|---|
| Colosseum → Italy | yes (L11: rank 84, others 170–3726) | rule yes, but ranks 16,281 / 56,576 / 10,766 | 5.39 / 21.02 (26%) | 5.91 / 18.01 (33%) | 0.94, 2.26, 1.44 | evoked, present, not forwarded |
| Mozart → Salzburg | yes (L21: rank 1, others 23–2019) | yes: rank 1 at −8 (others 22–2577) | 2.16 / 6.12 (35%) | 1.98 / 5.01 (40%) | 0.69, 2.09, 1.14 | evoked, present, not forwarded |
| York University → Toronto | yes (L23: rank 0, others 4–16,039) | yes: rank 13 at −8 (others 180–10,256) | 2.29 / 6.85 (33%) | 0.17 / 0.43 (39%) | 0.96, 3.21, 1.83 | evoked, present, not forwarded |

**Overall Q2: mixed.** Three bridges are evoked; none is "unasked broadcast" or "asked-only".

**Odd answers.**
- **Colosseum's "present" is only relative.** Italy's rank in the answer region of the bridge-free prompt
  is in the tens of thousands; the rule only asks that it beat the other clues' ranks for Italy. For Mozart
  (rank 1 at −8) and York (rank 13 at −8) the bridge is genuinely present.
- **The swap is forwarded in all three, just less.** Its per-dose value is above every non-lens p95 for
  Colosseum at both layers and for Mozart at L_read. Mozart at L_early is just below random lens-space
  (1.98 vs 2.05). York is below random lens-space at L_read (2.29 vs 3.21) and below all three at L_early.
  Every bridge fails "forwarded" on the 50%-of-main test (26–40% of the main question).

## V3: York, one swap, several questions (per dose; descriptive)

| layer | letter | province | country | bridge-free | max non-lens p95 (letter / bridge-free) |
|---|---|---|---|---|---|
| 19 | 1.09 | 0.82 | 1.30 | 0.68 | 1.47 / 1.86 |
| 23 | 1.57 | 1.62 | 1.43 | 1.24 | 2.58 / 2.43 |
| 25 | 4.85 | 4.96 | 3.15 | 1.57 | 2.32 / 2.11 |
| 27 | 1.99 | 4.07 | 3.25 | 2.68 | 2.38 / 2.78 |
| 29 | 7.24 | 5.57 | 3.31 | 2.56 | 2.87 / 3.19 |

- The province and country questions use the same partners. In the province question, Ottawa keeps the
  answer Ontario, while Montreal and Calgary change it. In the country question, every partner keeps the
  answer Canada, so nothing is projected out.
- From L25 on, the country question forwards 0.65× (L25) and 0.46× (L29) the letter question's per-dose
  value; at L27 it forwards more (3.25 vs 1.99). It stays above its own non-lens controls' p95 (2.07, 2.24,
  2.70 at L25, L27, L29). The bridge-free prompt stays at or below its controls from L19 on.

## Deviations and implementation choices

- **Raw Δh** is saved at six layers (L_read, L_early and 4 profile layers) for the swaps, but only at
  L_read and L_early for the controls: 230 MB in all. Saving every control at six layers would have been
  about 690 MB.
- **The word pools and clue matrices** were resolved with the tokenizer on the pod and committed
  (`words_resolved.json`) before any run. The config's rule keeps the first 12 single-token words of
  each ordered candidate list.
- **"Present" and "evoked"** compare ranks between clues only (as config.yaml defines them); there is
  no absolute rank threshold. See the Colosseum odd answer above.
- **The reference kernel** was enforced by blocking flash-linear-attention's import (`--reference-kernel`);
  the log shows transformers' fallback message.
