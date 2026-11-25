# Experiment 006 on Qwen3.5-4B: is word content forwarded, and by shared attention units?

Raw numbers: `part_a.json`, `part_a_<prompt>.csv`. Log: `../../logs/qwen35_4b_part_a.log`. Reference kernel, A100.
Part A about 0.25 and Part B about 0.4 A100 hours. Part B results are in the second half of this report.

## Results in brief

- **The gate passes: 4 of 5 main questions and 3 of 3 bridge-free prompts.** Injecting a word's direction
  at the clue makes *that word* show up at the readout tokens more than other words do. Measured that
  way, out-of-kind words are 2.4–3.7× as specific as unembedding-matched random lens directions and
  6–13× as specific as non-word token pairs (per injected coefficient, at L_read).
- **The one failure, Mozart, is an unstable ratio.** Its out-of-kind specificity is 3.7× the
  unembedding-matched baseline (interval 1.8–6.1) and 9.0× the non-word baseline. But the non-word
  baseline's own bootstrap interval reaches below zero (−0.09 to 1.14), so the ratio's interval runs
  from −65 to 110.
- **The covariance-matched baseline behaves like experiment 005's isotropic random lens directions.** The two
  ratios agree within 0.3 everywhere.
- **Non-word token pairs barely arrive specifically.** Their share along their own target is 0.4–3%,
  against 6–23% for word pairs.
- **The asked-for boost reproduces.** Same-kind ÷ out-of-kind specificity is 3.0–4.4 in the letter
  questions, against 1.2–1.6 in their bridge-free prompts. In the number questions it is 1.5–1.6.
- **The swap's own specificity is the largest of all,** e.g. Colosseum 67 against 23 for same-kind
  words and 5.3 for out-of-kind words.

## Reproduction

| prompt | rows checked | max abs difference | names match | swap vs raw max abs |
|---|---|---|---|---|
| spider | 1,506 | 1.4e-4 | yes | 2.0e-5 |
| hockey | 1,506 | 3.0e-5 | yes | 2.0e-5 |
| york | 1,506 | 2.0e-4 | yes | 1.3e-4 |
| colosseum | 1,506 | 9.5e-5 | yes | 7.4e-5 |
| mozart | 1,506 | 1.5e-4 | yes | 6.2e-5 |
| colosseum bridge-free | 1,506 | 6.5e-5 | yes | 4.3e-5 |
| mozart bridge-free | 1,506 | 7.9e-5 | yes | 4.2e-5 |
| york bridge-free | 1,506 | 8.1e-4 | yes | 1.6e-5 |
| york province | 1,506 | 2.0e-4 | yes | 3.2e-5 |
| york country | 1,506 | 1.6e-4 | yes | 7.0e-5 |

- **What was checked:** every swap and control value@L in 005's tables, recomputed from the saved
  float16 raw Δh with directions rebuilt by 005's own code, seeds and draw order. All are within the
  1e-3 tolerance. Relative differences are large only where the value is near zero.
- **Swaps rerun:** the swaps were rerun to recover their signed per-position coefficients. Their Δh
  matches the saved raw Δh to within 1.3e-4.

## Gate (at L_read)

Each cell is out-of-kind median specificity per coefficient ÷ the baseline's, with its 95% bootstrap
interval (clustered by target word or direction). The gate uses the first two baseline columns; the
last two are experiment 005's families, described only.

| prompt | L_read | out-of-kind spec | ÷ unembedding-matched | ÷ non-word pairs | ÷ random lens (005) | ÷ on-manifold (005) | passes |
|---|---|---|---|---|---|---|---|
| spider | 27 | 1.62 | 3.15 (1.80–3.95) | 8.81 (4.93–14.21) | 3.43 (1.96–4.32) | 9.84 (4.77–15.82) | yes |
| hockey | 27 | 0.69 | 2.42 (1.96–2.89) | 9.00 (5.32–15.87) | 2.55 (2.12–3.13) | 7.48 (5.76–9.49) | yes |
| york | 29 | 5.25 | 3.05 (2.53–3.84) | 9.26 (5.19–18.55) | 2.83 (2.34–3.53) | 6.55 (4.99–9.41) | yes |
| colosseum | 29 | 5.29 | 2.78 (2.34–3.34) | 12.62 (7.23–15.72) | 2.80 (2.36–3.38) | 7.48 (6.05–9.60) | yes |
| mozart | 28 | 4.42 | 3.67 (1.79–6.07) | 8.95 (−65.4–110.1) | 3.64 (1.77–5.72) | 8.20 (3.64–17.54) | **no** |
| colosseum bridge-free | 29 | 4.96 | 2.48 (2.09–2.88) | 7.94 (5.54–10.37) | 2.51 (2.07–2.89) | 5.53 (3.80–7.02) | yes |
| mozart bridge-free | 28 | 4.57 | 2.94 (1.67–3.88) | 6.44 (3.48–9.32) | 3.13 (1.71–4.01) | 9.32 (4.94–12.35) | yes |
| york bridge-free | 29 | 7.13 | 2.91 (2.27–3.29) | 8.18 (5.00–14.88) | 3.05 (2.40–3.61) | 9.99 (7.10–15.47) | yes |
| york province | 29 | 3.89 | 2.68 (1.96–3.28) | 12.11 (4.46–49.45) | 2.44 (1.81–2.96) | 6.24 (4.13–10.03) | (described) |
| york country | 29 | 5.17 | 2.78 (2.12–3.51) | 9.50 (5.21–55.77) | 2.95 (2.25–3.79) | 8.46 (5.44–15.38) | (described) |

**Verdict: word content is forwarded** (4 of 5 main questions and 3 of 3 bridge-free prompts; the rule
needs 4 and 2).

**Described only:** against the unembedding-matched baseline alone, every prompt passes (lower bounds
1.67–2.53): 5 of 5 main questions and 3 of 3 bridge-free prompts.

## Per family, at L_read: ‖Δh‖ per dose / share along the target / specificity per coefficient (median)

| prompt | swap | same-kind | out-of-kind | random iso | random lens | on-manifold | unembed-matched | non-word pairs |
|---|---|---|---|---|---|---|---|---|
| spider | 20.9 / 0.157 / 5.41 | 12.1 / 0.102 / 2.36 | 11.4 / 0.069 / 1.62 | 3.8 / 0.052 / 0.18 | 7.6 / 0.063 / 0.47 | 5.0 / 0.038 / 0.16 | 7.8 / 0.068 / 0.51 | 4.7 / 0.022 / 0.18 |
| hockey | 11.7 / 0.136 / 2.85 | 5.9 / 0.090 / 1.07 | 5.3 / 0.078 / 0.69 | 1.6 / 0.064 / 0.10 | 3.3 / 0.082 / 0.27 | 2.1 / 0.048 / 0.09 | 3.5 / 0.082 / 0.28 | 1.8 / 0.020 / 0.08 |
| york | 85.4 / 0.081 / 20.35 | 78.1 / 0.124 / 19.21 | 46.5 / 0.066 / 5.25 | 17.6 / 0.046 / 0.83 | 34.1 / 0.056 / 1.86 | 22.4 / 0.037 / 0.80 | 35.5 / 0.048 / 1.73 | 27.1 / 0.015 / 0.57 |
| colosseum | 102.9 / 0.226 / 66.56 | 42.2 / 0.229 / 23.08 | 18.3 / 0.112 / 5.29 | 6.0 / 0.067 / 0.53 | 13.8 / 0.097 / 1.89 | 9.2 / 0.052 / 0.71 | 14.6 / 0.099 / 1.90 | 9.0 / 0.021 / 0.42 |
| mozart | 74.9 / 0.093 / 13.28 | 68.5 / 0.104 / 13.42 | 46.7 / 0.055 / 4.42 | 16.1 / 0.040 / 0.61 | 37.1 / 0.033 / 1.21 | 21.7 / 0.027 / 0.54 | 36.9 / 0.037 / 1.20 | 30.5 / 0.007 / 0.49 |
| colosseum bridge-free | 40.7 / 0.117 / 17.64 | 27.2 / 0.113 / 7.77 | 25.8 / 0.100 / 4.96 | 11.1 / 0.053 / 0.67 | 19.4 / 0.090 / 1.98 | 15.8 / 0.052 / 0.90 | 19.6 / 0.088 / 2.00 | 13.7 / 0.024 / 0.62 |
| mozart bridge-free | 33.1 / 0.062 / 3.39 | 31.1 / 0.103 / 6.88 | 24.7 / 0.102 / 4.57 | 8.8 / 0.050 / 0.45 | 20.7 / 0.070 / 1.46 | 12.5 / 0.042 / 0.49 | 20.7 / 0.074 / 1.55 | 16.5 / 0.017 / 0.71 |
| york bridge-free | 34.8 / 0.084 / 10.10 | 28.6 / 0.127 / 8.86 | 25.9 / 0.152 / 7.13 | 10.9 / 0.056 / 0.64 | 22.1 / 0.105 / 2.33 | 19.2 / 0.041 / 0.71 | 23.0 / 0.112 / 2.45 | 20.9 / 0.020 / 0.87 |

At L_early (`part_a.json`), the ordering is the same where content has arrived (hockey 24, York 18,
Colosseum 28, Mozart 27). At spider's L_early (14) nothing has arrived for any family: every value is
within ±0.04.

**Asked-for boost** (same-kind ÷ out-of-kind specificity, L_read):

| | main question | bridge-free prompt |
|---|---|---|
| york | 3.66 | 1.24 |
| colosseum | 4.37 | 1.57 |
| mozart | 3.04 | 1.51 |
| spider | 1.46 | – |
| hockey | 1.56 | – |
| york province / country | 2.96 / 2.23 | – |

## Odd answers and notes

- **Mozart's non-word ratio** has an interval of −65 to 110, because the non-word baseline's median
  specificity is uncertain around a small value (0.49, interval −0.09 to 1.14). Mozart passes against
  the unembedding-matched baseline (lower bound 1.79). The ratio rule turns a small, noisy denominator
  into a fail.
- **The swap's own intervals have only 3 clusters** (its 3 partners), so they are wide. Mozart's runs
  from −0.09 to 13.3.
- **Changes made before any run** (both are in the config's history; the GPT-2 test showed the
  original versions made the gate trivially easy):
  - **Unembedding-matched draws use zero mean.** With the vocabulary's mean included, all draws shared
    its common component and their specificity vanished.
  - **Non-word tokens are ordered pairs,** u = unit(v_y − v_x) read along v_y, like the word families.
    As single tokens they inject mostly the common component.
- **Specificity's comparison set:** a word pair is compared with the other words of its pool, excluding
  its own source and target. A random family is compared with the other 49 directions of that family.
- **Normalisation:** each run is divided by the injected coefficient along its read direction. That is
  the mean over injection layers and clue positions of c(l, p) |b − a| ⟨u(l), t̂(l)⟩, signed.


# Part B: a shared set of attention units

Results: `part_b*.json`. Log: `../../logs/qwen35_4b_b*.log`. Set-up: `part_b_setup.json`.

## Results in brief

- **Verdict: shared carriers.** S is 10 attention units chosen on the selection half: spider, York's
  three questions and the York bridge-free prompt. On every one of the 5 held-out test prompts, with held-out
  words, patching S's outputs at the three readout tokens back to the un-injected run removes 73–91% of
  the word-specific transport. Its null of 100 layer-matched random sets reaches at most 0.02–0.22
  (95th percentile).
- **As good as each prompt's own best set:** S's necessity is 0.91–1.00× the prompt's own top 10 (5 of 5).
- **Sufficiency 0.70–0.86:** copying S's outputs from the injected run into the clean run recreates most
  of the transport.
- **It carries the real bridges:** on the three test main questions, S removes 57–79% of the bridge
  swap's own specificity (null p95 ≤ 0.07). So the real bridges use it (3 of 3).
- **Generic, not word-selective (by the rule).** S also carries 23–62% of the non-word token transport.
  That is less than half of its word necessity in 3 of 5 test prompts; the rule needs 4.
- **Compact:** the top 5 units already carry 51–77%, and 20 units carry 82–117%.
- **It matters for real answers:** mean-ablating S at every position lowers the clean answer's log P by
  3.6 (hockey), 4.2 (Mozart) and 0.39 (Colosseum), and by ≈ 0.02 in the bridge-free prompts.
- **MLP blocks carry little at the readout tokens:** no single block exceeds 0.05 in the test prompts.
- **Reading:** a small, shared set of mid-to-late attention heads carries injected word content from the
  clue into the answer region, for new words and for bridges it was never chosen on, and the real
  bridges use it. It is the last hop into the readout tokens (see the caveats) and is not specific to
  word-like content.

## Set-up

- **Words, split by seed 20261124:**
  - selection: basket, bucket, button, carpet, engine, helmet, kettle, ladder, mirror, saddle, tunnel, window;
  - test: apple, blanket, bottle, candle, guitar, hammer, lantern, mountain, pencil, pillow, ribbon, wallet.
- **Directions per prompt:** 50 ordered pairs within the half's words, 50 unembedding-matched draws, and
  25 non-word token pairs within the half's 25 tokens.
- **Dose:** the prompt's first partner's swap. For York's province and country questions, the York letter
  question's swap.
- **T** = out-of-kind specificity per injected coefficient at L_read, as in Part A.
- **Necessity** is a ratio of sums over the directions.

## B0: timing

256 patched rows took 5.2 s (20 ms per row). B1–B4 fit the budget, so B1 was not cut.

## B1: ranking (selection directions)

Top units by exact necessity (S = softmax head, G = gated-delta head; layer.index):

| prompt | top 6 (exact necessity) | best of 32 random linear heads |
|---|---|---|
| spider | G22.15 0.36, S19.2 0.16, S23.0 0.15, G25.9 0.10, S23.8 0.09, G18.25 0.09 | 0.009 |
| york | S23.8 0.16, S23.0 0.14, S19.1 0.11, G22.15 0.10, S19.2 0.08, S23.9 0.07 | 0.008 |
| york province | S23.8 0.18, S19.2 0.17, S23.0 0.14, S19.1 0.10, S23.9 0.08, S27.6 0.07 | 0.002 |
| york country | S19.2 0.14, S23.8 0.11, S23.0 0.10, S19.1 0.08, S27.6 0.07, S27.4 0.06 | 0.002 |
| york bridge-free | S27.6 0.13, S27.4 0.13, S23.0 0.11, S19.2 0.11, S27.5 0.07, S23.9 0.07 | 0.001 |
| hockey | G22.15 0.47, S19.1 0.09, S23.0 0.09, G18.25 0.08, S19.2 0.07, G16.11 0.06 | 0.001 |
| colosseum | G22.15 0.14, S19.2 0.12, S23.0 0.10, G25.9 0.08, S27.6 0.07, S23.8 0.07 | 0.001 |
| colosseum bridge-free | S19.2 0.22, S23.0 0.12, G22.15 0.11, S27.6 0.08, S19.1 0.07, S19.3 0.07 | 0.002 |
| mozart | S23.8 0.41, S23.0 0.14, G22.15 0.14, S23.2 0.13, S19.1 0.11, S19.2 0.10 | 0.001 |
| mozart bridge-free | S23.0 0.20, S27.4 0.14, S19.2 0.13, G22.15 0.11, S27.5 0.10, S23.9 0.09 | 0.001 |

The test prompts appear here with selection directions only, for B4.

- **Attribution recall.** The 32 random gated-delta heads, which attribution did not pick, reach at
  most 0.009, against 0.06–0.47 for the top units. The count I logged ("random heads above the 64th
  attribution-ranked head") is uninformative, because that head's exact necessity is slightly negative.
- **MLP blocks** (exact, per block): at most 0.145 (York L27) and mostly below 0.03.

## B2: S

- **S (top 10):** S19.2, S23.0, G22.15, S23.8, S19.1, S27.6, S23.9, S27.4, G18.25, S19.11. That is
  eight softmax heads in layers 19, 23 and 27, plus two gated-delta heads. Each is in the top 64 of 4–5 of
  the 5 selection prompts.
- **Mean necessity over the selection prompts:** 0.13, 0.13, 0.13, 0.11, 0.08, 0.07, 0.06, 0.06, 0.05, 0.04.
- **Larger sets:** the top-20 set adds S27.5, G25.9, S23.2, S23.10, G20.4, S27.8, S19.14, G18.24, S23.11
  and S19.3. The top-40 set is in `part_b2.json`.

## B3: test half (test words, test prompts)

| test prompt | S necessity (null median / p95 / max) | curve k = 5 / 10 / 20 / 40 | own top 10 | sufficiency | non-word | bridge swap (null p95) | clean Δ log P |
|---|---|---|---|---|---|---|---|
| hockey (8 of S in range) | 0.75 (0.004 / 0.022 / 0.030) | 0.67 / 0.75 / 0.83 / 0.94 | 0.79 | 0.72 | 0.62 | 0.79 (0.021) | −3.59 |
| colosseum | 0.73 (0.008 / 0.034 / 0.066) | 0.51 / 0.73 / 0.81 / 0.89 | 0.73 | 0.70 | 0.43 | 0.57 (0.003) | −0.39 |
| colosseum bridge-free | 0.84 (0.012 / 0.131 / 0.192) | 0.57 / 0.84 / 1.00 / 1.10 | 0.89 | 0.77 | 0.41 | – | −0.01 |
| mozart | 0.91 (0.012 / 0.217 / 0.235) | 0.77 / 0.91 / 1.17 / 1.23 | 1.01 | 0.86 | 0.23 | 0.71 (0.072) | −4.21 |
| mozart bridge-free | 0.86 (0.014 / 0.102 / 0.145) | 0.55 / 0.86 / 1.02 / 1.09 | 0.91 | 0.82 | 0.35 | – | −0.02 |

**MLP blocks** (necessity per block against blocks of other layers at the same positions): the largest
are Colosseum L28 0.05 and L27 0.03, and Mozart L26 0.02. Everything else is ≤ 0.003 (`part_b3.json`).

**Verdict and labels:**
- **shared:** 5 of 5 at ≥ 0.5 and above the null's 95th percentile; the rule needs 4.
- **as good as prompt-specific:** 5 of 5.
- **word-selective: no, so S is generic.** Its non-word ÷ word necessity is 0.83, 0.58, 0.49, 0.25 and
  0.41, so 3 of 5 are below 0.5 and the rule needs 4.
- **carries real bridges:** 3 of 3.

## B4: per-prompt top 10

- **Overlap with S:** each prompt's own top 10 (selection directions) shares Jaccard 0.33–0.82 with S.
  The null's 95th percentile, permuting units within kind and layer, is 0.12–0.19.
- **Overlap between prompts:** all 45 pairs of prompts overlap above their null; the median Jaccard is 0.43.

## Caveats

- **Necessity finds the last hop.** It patches the units' outputs at the three readout tokens only. So
  it credits whatever finally writes there; relays at intermediate tokens and amplification at the clue
  are not separated out.
- **The readout tokens are the same template newlines in every prompt.** Some of the sharing may be
  positional (the same heads write to those positions in every prompt). The bridge swaps and the clean-
  answer effect show the units matter for real content, but that alone does not rule out position.
- **The necessity curve goes above 1 for k = 20 and 40** in three prompts: restoring more units pushes
  the transport past zero.
- **Hockey's L_read (27) excludes S's two layer-27 heads**, so 8 of S's 10 units were tested there.
- **Deviations from Part A** (zero-mean unembedding draws, non-word tokens as pairs) carry over, since
  Part B uses the same measures.
