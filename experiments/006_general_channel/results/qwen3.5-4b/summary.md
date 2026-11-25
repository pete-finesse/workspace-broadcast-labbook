# Experiment 006 on Qwen3.5-4B: is word content really forwarded? (Part A)

Raw numbers: `part_a.json`, `part_a_<prompt>.csv`. Log: `../../logs/qwen35_4b_part_a.log`. Reference kernel, A100.
About 0.25 GPU hours. Part B has not run.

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
