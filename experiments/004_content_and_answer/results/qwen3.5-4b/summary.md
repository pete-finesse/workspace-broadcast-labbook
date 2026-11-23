# Experiment 004 on Qwen3.5-4B: separate carrying the bridge from forming the answer

**Stopped at the W0 gate.** W0 passes in 2 of 5 questions; the fixed rule needs 4. By the decision rules the
overall verdict is **"no content to trace"**, so W1–W3 were not run. None of the failures is clean, and
both named fail modes are only partly met (details below).

Logs: `../../logs/qwen35_4b_w0.log`, `../../logs/kernel_check_*.log`. Raw numbers: `w0.json`, `w0_swaps.csv`.

## What W0 measures

- **Swap.** Arm c moves the bridge's lens component onto the partner at the clue tokens only, at the window
  layers. The content C(p) = ⟨h_p, d⟩ is read after block L_r − 1 at offsets −8, −5 and −1, with
  d = unit(v_partner − v_bridge) at that lens layer. jlens records the output of block l for lens layer l,
  so the residual and the lens layer are paired.
- **Natural ΔC.** C on 003's natural prompt for the partner, minus C on the original prompt, along the same d.
- **Leakage control.** The bridge's own coefficient (h·a), moved along another question's pair at the clue
  tokens, read along that pair's direction. **Transported share** = ΔC(p) ÷ the mean ΔC at the clue tokens.
- **Noise floor.** The 95th percentile of |ΔC(p)| along 200 pairs of same-kind words.
- **Pass** (per question): at one offset or more, mean natural ΔC > 0 and above the floor; mean arm-c ΔC
  above the floor; and the arm-c share ≥ 2 × the leakage share.

## W0 results

Means over the question's three swaps. Offsets −8, −5, −1.

| question | arm-c ΔC | natural ΔC | noise floor | arm-c share | leakage share (pair) | passes |
|---|---|---|---|---|---|---|
| spider | 1.01, 0.35, 0.27 | 2.22, 0.62, 0.45 | 0.35, 0.14, 0.11 | 0.162, 0.055, 0.044 | 0.091, 0.038, 0.035 (Italy → France) | no |
| hockey | 1.34, 0.52, 0.24 | 2.94, 1.56, 0.85 | 0.37, 0.13, 0.05 | 0.196, 0.077, 0.035 | 0.035, 0.024, 0.013 (Salzburg → Vienna) | **yes** (all three) |
| york | 4.44, 3.83, 2.79 | 1.90, 1.67, 1.16 | 1.90, 1.69, 1.43 | 0.696, 0.602, 0.439 | 0.215, 0.154, 0.091 (spider → bee) | no |
| colosseum | 6.29, 4.44, 5.60 | 8.15, 6.02, 7.05 | 0.88, 0.71, 0.88 | 1.886, 1.336, 1.704 | 0.065, 0.037, 0.055 (hockey → tennis) | **yes** (all three) |
| mozart | 2.94, 1.96, 1.90 | 2.04, 1.16, 1.13 | 0.93, 0.63, 0.63 | 0.579, 0.385, 0.372 | 0.300, 0.236, 0.239 (Toronto → Ottawa) | no |

**Why each failing question fails:**
- **Spider.** Natural and swap ΔC are both above the floor. The swap's share is 1.8× the leakage share at
  −8, and 1.3–1.4× at −5 and −1, against the 2× the rule needs.
- **York.** The swap's share is 3.2–4.8× leakage. But the natural ΔC equals or misses the noise floor:
  1.90 against 1.90 at −8, 1.67 against 1.69, 1.16 against 1.43. York's floor is high because the
  swap's change at those positions also projects strongly on other city pairs.
- **Mozart.** Natural and swap ΔC are above the floor. The swap's share is 1.93× leakage at −8 and 1.6×
  at −5 and −1. Its leakage pair, Toronto → Ottawa, is also a pair of cities (see deviations).

**No outright failure.** Natural ΔC is positive in all five questions and above
the floor in four. The swap moves its content 1.3–29× as strongly as the leakage control moves an
unrelated direction, never less. The gate fails on narrow margins in three questions.

### Per swap (arm c): flip, ΔC, and the partner's lens rank at −8, −5, −1

| question | partner | flip (logits) | ΔC | partner rank, run A | partner rank, run B |
|---|---|---|---|---|---|
| spider | bee | 6.5 | 0.91, 0.34, 0.28 | 165, 9227, 19622 | 17, 4330, 10259 |
| spider | dog | 5.8 | 1.15, 0.36, 0.28 | 83839, 3886, 3454 | 3568, 1957, 1978 |
| spider | beetle | 7.6 | 0.98, 0.34, 0.26 | 216, 846, 2376 | 24, 561, 1625 |
| hockey | tennis | 1.7 | 1.31, 0.52, 0.25 | 33, 1526, 2026 | 15, 780, 1326 |
| hockey | golf | 1.6 | 1.33, 0.53, 0.25 | 139, 9803, 15486 | 19, 3728, 8657 |
| hockey | basketball | 7.2 | 1.38, 0.52, 0.22 | 8, 389, 721 | 1, 196, 452 |
| york | Ottawa | 9.8 | 4.16, 3.38, 2.39 | 10, 3, 4 | 0, 0, 0 |
| york | Montreal | 14.1 | 4.16, 3.65, 2.62 | 4, 2, 3 | 0, 2, 2 |
| york | Calgary | 11.5 | 4.99, 4.45, 3.36 | 20, 16, 30 | 0, 0, 0 |
| colosseum | France | 16.1 | 6.49, 4.72, 5.87 | 45, 29, 62 | 0, 0, 0 |
| colosseum | Germany | 15.6 | 7.22, 4.83, 5.74 | 56, 45, 64 | 0, 0, 0 |
| colosseum | Russia | 9.9 | 5.15, 3.75, 5.17 | 76, 74, 168 | 0, 0, 0 |
| mozart | Vienna | 7.3 | 2.95, 1.86, 1.72 | 23, 2, 4 | 0, 0, 0 |
| mozart | Munich | 8.2 | 3.34, 2.23, 2.18 | 4, 3, 3 | 0, 0, 0 |
| mozart | Prague | 10.7 | 2.54, 1.79, 1.79 | 3, 1, 1 | 0, 0, 0 |

- **In the letter questions,** the partner's name becomes the lens's top token at all three readout
  positions after the clue-only swap (Montreal reaches rank 2 at −5 and −1). Those positions are unedited
  and come after the question.
- **In spider and hockey,** the partner stays at lens rank 1–10,000 at −5 and −1. Their flips in arm c are
  smaller; two hockey swaps (1.6–1.7 logits) would fall below W1's 3-logit floor.
- **Arm d moves far more content** to those positions (mean ΔC 4.9–13.7 at −8), but arm d edits every
  position up to the one before last.

### Onsets: measured vs saved

The answer's first token is in the lens top 10 at the last position, from the measured layer onward:

| question | saved onset (used for L_r) | measured |
|---|---|---|
| spider | 21 | 28 |
| hockey | 21 | 28 |
| york | 24 | 30 |
| colosseum | 27 | 30 |
| mozart | 24 | 29 |

The measured onsets are 3–7 layers later. C was read at the saved onset − 1, the rule fixed in config.yaml.

### cos(d, e): bridge direction vs answer direction

| question | cos(d, e) per partner | null p95 of \|cos\| (same-kind pairs) |
|---|---|---|
| spider | 0.01, 0.04, −0.01 | 0.04–0.05 |
| hockey | 0.02, −0.01, 0.02 | 0.03–0.04 |
| york | 0.21, 0.21, 0.18 | 0.08–0.09 |
| colosseum | 0.14, 0.13, 0.10 | 0.09–0.10 |
| mozart | 0.18, 0.14, 0.12 | 0.06–0.17 |

In the letter questions, d is somewhat aligned with the answer direction (0.10–0.21, above the null in
most cases). So for them the two targets are not fully separable. For the number questions they are.

### Screening (for W1 and W3, not used)

- **Same-answer partners kept:** spider tick and crab (both Eight); hockey volleyball (Six); York Tokyo and
  Tampa (T); Colosseum Iran and India (I); Mozart Stuttgart and Sofia (S).
- **Second questions, first kept per bridge:**
  - spider: none. "First letter of the animals that spin webs" gets W, the letter of the clue word, with
    P 0.68. The letter count gets P 0.18.
  - hockey: none. The first-letter question gets I (P 0.49, just under 0.5; drop 0.84); the letter count
    gets P 0.17.
  - York: the province (Ontario, P 0.99, ablation drop 0.95).
  - Colosseum: the last letter (answer I, P 0.64, drop 1.00).
  - Mozart: the last letter (answer S, P 0.57, drop 0.98).
  So only 3 bridges keep a second question.
- **The "last letter" questions are answered with the first letter** (Italy → I, Salzburg → S). The partners'
  hop-2 "end with" answers have P ≤ 0.04. These kept questions would not test what they were meant to.
- **Bridge-free controls kept** (ablation drop < 0.1): York (Y), Colosseum (C) and Mozart (M). Spider (drop
  0.42) and hockey (0.21) were not kept.

## Kernel and GPU check

- **GPU switch:** H100 → A100-SXM4-80GB.
- **Reference kernel:** with the reference PyTorch kernel, 4 of 003's swaps reproduce 003's flips to
  within 0.0005% (spider bee, hockey golf, York Montreal, Colosseum Germany). W0 ran on this kernel.
- **Fast kernel:** flash-linear-attention 0.6.0 (with fla-core 0.6.0 and einops 0.8.2; torch 2.9.1,
  transformers 5.23.0 and triton 3.5.1 unchanged) reproduces them to within 0.05%.
- **Timing is inconclusive.** One timing of 256 patched rows gave 19 ms per row with the reference kernel
  and 69 ms with the fast kernel. That single measurement includes the fast kernel's first-call
  compilation, so it shows nothing about steady-state speed.

## GPU time

About 0.2 A100 hours for this step (15:51–16:01 pod time), plus the setup of the new pod.

## Deviations and implementation choices

- **Mozart's leakage pair** (Toronto → Ottawa, from the York question) is a pair of cities, so it is not
  unrelated in kind to Salzburg → Vienna. Moving it may carry some of the same "city" content. The pairing
  was fixed in the config before the run, rotating each question's control onto another question's first
  pair. Mozart's 1.93× leakage ratio, just under the threshold, should be read with this in mind.
- **The controls' bridge-removal check** removes the lens direction at every prompt position, because the
  control prompts start with the question.
- **The noise floor** uses the arm-c swaps' change at the readout positions, projected on 200 ordered pairs
  of same-kind words (excluding the bridge and its partners). It is computed per offset, pooled over the
  question's swaps.
