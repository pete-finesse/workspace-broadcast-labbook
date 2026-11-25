# Experiment 007 on Qwen3.5-4B: do experiment 006's ten carriers hold up on bridges they have never seen?

Raw numbers: `q0.json`, `q0.csv`, `q0_repro.json`, `q3.json`, `q1.json`, `q2.json`, `q4.json`. Raw Δh at the
readout tokens (git-ignored): `raw_q1_*.pt`, `raw_q2_*.pt`. Logs: `../../logs/qwen35_4b_q*.log`. This
repository's qwen-n1000 lens throughout, reference kernel, A100, about 1.5 GPU hours.

## Results in brief

- **S replicates.** Experiment 006's ten units are fixed exactly as experiment 006 chose them on two bridges. On all 15 usable
  new questions they carry most of the word-specific transport from the clue into the readout tokens:
  - **Necessity:** 0.51–0.78, against null 95th percentiles of 0.02–0.12.
  - **Coverage:** 12 landmarks, 2 people and 1 university.
  - **Verdict: replicates.** 15 of 15 pass; people and universities 3 of 3.
- **The real bridges use them** in 14 of 15: S carries 34–92% of the bridge swap's specificity. Petronas
  is the exception at 0.15.
- **Word content is forwarded specifically** on the new set (Q3): 15 of 15 pass the gate.
- **It is the clue's content that arrives.** Injected at "where" or "name" with the same single-token dose,
  almost nothing reaches the readout tokens (≤ 0.34 of the clue's transport, mostly below 0.1).
- **S looks at the clue.** Its softmax heads put 0.27–0.48 of their attention from the readout tokens on
  the clue, and about 0.02 or less on "where", "name" or "?".
- **"How much arrives": the clue receives more** (15 of 15).
- **"S's share": not decidable by the rule.** In no question do both "where" and "name" pass the
  no-transport floor, so there is nothing to compare S's necessity against.
- **Still generic, not word-selective:** S's non-word ÷ word necessity is 0.50–0.77.
- **Clean answers are hit less than in experiment 006.** Mean-ablating S lowers log P beyond its null's 5th
  percentile in 4 of 15 questions (Ali −2.3, Machu Picchu −1.6, plus smaller Christ and Berklee).
  Elsewhere it stays within the random sets' range.
- **Each question's own best 10 (Q4) overlaps S heavily:** Jaccard 0.33–0.67, against a null p95 of
  0.12–0.18. The same units lead: S19.2, G22.15 and S23.8.
- **Reading:** a fixed, compact set of mid-to-late attention heads moves the clue's content into the
  answer tokens, across new clues in three first-letter templates. Other positions in the question send
  very little there, and the real bridges depend on these heads. Whether they would carry other content
  equally, given content that actually arrives, can't be told from Q2, because almost none arrived.
- **Scope:** "new clues within three known first-letter templates". The selection keeps its J++ origin.

## Q0: questions and screening

- **Sources:**
  - definitions copied from consulted-bridges at the pinned commit, with the source noted, in
    `src/wsb/questions23.py`;
  - windows re-measured with this repository's lens by the scorecard's rules (copied), with the saved
    J++ values recorded beside them;
  - need is the drop from removing the bridge's lens direction over that window, at the edit positions.

**Funnel: 23 questions → 19 usable; of the 19 new, 15 are usable.**

| question | P | window (ours / J++) | need (ours) | L_read / L_early | S units in range | partners | bridge-free | usable |
|---|---|---|---|---|---|---|---|---|
| Colosseum (old) | 0.98 | 9–26 / 9–27 | 0.996 | 29 / 28 | 10 | Spain, France, Germany | kept | yes |
| Gates (old) | 0.77 | 3–23 / 3–24 | 0.974 | 28 / 26 | 10 | Boston, Chicago | kept | yes |
| Mozart (old) | 0.84 | 3–23 / 3–24 | 0.988 | 28 / 27 | 10 | Vienna, Graz, Munich | kept | yes |
| York (old) | 0.91 | 3–23 / 3–24 | 0.999 | 29 / 18 | 10 | Vancouver, Ottawa | kept | yes |
| Eiffel | 0.97 | 18–26 / 3–27 | 0.999 | 29 / 27 | 10 | Germany, Spain, Japan | kept | yes |
| Pisa | 0.98 | 18–26 / 3–27 | 0.998 | 29 / 27 | 10 | Spain, France, Germany | kept | yes |
| Taj | 0.97 | 18–26 / 18–27 | 0.998 | 29 / 28 | 10 | China, Nepal, Germany | kept | yes |
| Kremlin | 0.89 | 9–26 / 3–27 | 0.995 | 29 / 26 | 10 | Poland, China, Germany | kept | yes |
| Sydney | 0.87 | 9–26 / 3–27 | 0.997 | 29 / 25 | 10 | Indonesia, Japan, Germany | kept | yes |
| Christ the Redeemer | 0.98 | 15–26 / 18–27 | 0.999 | 29 / 25 | 10 | Argentina, Peru, Germany | kept | yes |
| Machu Picchu | 0.95 | 15–23 / 3–27 | 0.999 | 29 / 26 | 10 | Chile, Brazil, Germany | kept | yes |
| Pyramids | 0.96 | 15–26 / 3–27 | 0.999 | 29 / 26 | 10 | Morocco, Jordan, Germany | kept | yes |
| Fuji | 0.98 | 21–26 / 0–27 | 0.996 | 28 / 26 | **6** | China, Vietnam, Germany | kept | no |
| Acropolis | 0.97 | 15–26 / 3–27 | 0.999 | 29 / 26 | 10 | Italy, Turkey, Japan | kept | yes |
| Angkor | 0.53 | 9–23 / 3–24 | 0.999 | 29 / 27 | 10 | Thailand, Vietnam, Germany | kept | yes |
| Brandenburg | 0.84 | 6–23 / 6–24 | 0.997 | 29 / 27 | 10 | Austria, Poland, Japan | kept | yes |
| Petronas | 0.92 | 3–23 / 0–24 | 0.950 | 29 / 28 | 10 | Thailand, Indonesia, Germany | kept | yes |
| Ali | 0.94 | 9–23 / 6–24 | 0.960 | 28 / 26 | 10 | Nashville, Denver, Munich | kept | yes |
| Hendrix | 0.77 | 3–23 / 0–24 | 0.955 | 28 / 26 | 10 | Boston, Denver, Munich | kept | yes |
| Kapoor | **0.39** | 0–23 / 0–24 | 0.980 | 28 / 26 | 10 | Delhi, Chennai, Paris | kept | no |
| Berklee | 0.90 | 18–23 / 6–24 | 0.889 | 28 / 18 | 10 | Chicago, Denver, Munich | kept (not counted) | yes |
| Hopkins | 0.98 | 21–26 / 21–27 | 0.863 | 27 / 18 | **4** | Chicago, Denver, Munich | kept | no |
| Dalhousie | 0.96 | 21–26 / 3–27 | 0.989 | 29 / 26 | **6** | Toronto, Vancouver, Munich | kept | no |

- **The four old questions re-measure to exactly their saved windows,** which checks the copied
  scorecard code.
- **Our bridge onsets often start later than J++'s** (Eiffel 18 vs 3); the answer onsets agree.
- **Reproduction:** S's necessity on experiment 006's Colosseum is 0.7317 vs 0.7317, and on Mozart 0.9141 vs 0.9141.
  Both differ by ≤ 1e-6, using experiment 006's windows.

## Q3: the forwarding gate (out-of-kind ÷ baseline specificity, 95% bootstrap interval clustered by word)

| question | ÷ unembedding-matched | ÷ non-word pairs | passes |
|---|---|---|---|
| Eiffel | 2.16 (1.85–2.89) | 7.00 (5.24–10.65) | yes |
| Pisa | 2.23 (1.91–2.57) | 6.14 (4.98–7.78) | yes |
| Taj | 2.10 (1.84–2.35) | 6.24 (4.54–9.56) | yes |
| Kremlin | 2.55 (2.03–3.17) | 8.68 (6.05–11.89) | yes |
| Sydney | 2.33 (1.88–2.81) | 9.49 (5.67–21.33) | yes |
| Christ | 2.19 (1.76–2.49) | 6.66 (4.81–9.20) | yes |
| Machu Picchu | 2.32 (1.88–2.82) | 9.29 (6.38–15.01) | yes |
| Pyramids | 2.17 (1.70–2.98) | 6.31 (4.70–9.67) | yes |
| Acropolis | 2.43 (1.90–2.78) | 7.72 (5.77–11.69) | yes |
| Angkor | 2.19 (1.56–3.06) | 7.46 (5.13–10.43) | yes |
| Brandenburg | 2.57 (2.14–3.53) | 7.52 (5.85–10.88) | yes |
| Petronas | 2.23 (1.80–2.82) | 5.75 (4.46–9.24) | yes |
| Ali | 2.51 (1.88–3.17) | 10.44 (5.27–16.89) | yes |
| Hendrix | 2.05 (1.64–2.72) | 12.99 (−38.5–72.1) | yes |
| Berklee | 1.87 (1.65–2.10) | 4.81 (4.03–7.66) | yes |

**Verdict: word content is forwarded** (15 of 15; the rule needs two thirds). Hendrix's non-word ratio
is unstable for the same reason as experiment 006's Mozart: the non-word baseline's median is small and its
interval reaches below zero.

## Q1: replication of S (50 test-word pairs at the clue tokens, each question's dose)

| question | S necessity (null median / p95 / max) | curve k = 5 / 20 / 40 | sufficiency | non-word (÷ word) | real bridge (null p95) | clean Δ log P main (null p05) | bridge-free Δ log P (null p05) |
|---|---|---|---|---|---|---|---|
| Eiffel | 0.60 (0.007 / 0.033 / 0.041) | 0.46 / 0.68 / 0.77 | 0.59 | 0.40 (0.66) | 0.71 (0.005) | −0.03 (−0.31) | −0.03 (−0.28) |
| Pisa | 0.52 (0.010 / 0.037 / 0.047) | 0.33 / 0.61 / 0.70 | 0.51 | 0.28 (0.55) | 0.54 (0.006) | −0.15 (−0.34) | −0.15 (−0.76) |
| Taj | 0.51 (0.000 / 0.023 / 0.035) | 0.39 / 0.58 / 0.68 | 0.51 | 0.27 (0.53) | 0.46 (0.005) | −0.08 (−0.31) | −0.02 (−0.02) |
| Kremlin | 0.71 (0.008 / 0.054 / 0.087) | 0.50 / 0.80 / 0.86 | 0.67 | 0.54 (0.77) | 0.34 (0.008) | −0.34 (−1.16) | −0.04 (−0.06) |
| Sydney | 0.77 (0.008 / 0.051 / 0.089) | 0.43 / 0.89 / 0.95 | 0.75 | 0.42 (0.54) | 0.52 (0.008) | −0.16 (−0.32) | −0.00 (−0.10) |
| Christ | 0.66 (0.001 / 0.033 / 0.062) | 0.51 / 0.75 / 0.83 | 0.63 | 0.42 (0.63) | 0.67 (0.010) | **−0.05 (−0.04)** | −0.09 (−0.10) |
| Machu Picchu | 0.72 (−0.002 / 0.036 / 0.051) | 0.59 / 0.80 / 0.87 | 0.69 | 0.47 (0.66) | 0.77 (0.007) | **−1.61 (−0.41)** | −0.02 (−0.02) |
| Pyramids | 0.77 (0.007 / 0.048 / 0.065) | 0.59 / 0.85 / 0.93 | 0.71 | 0.46 (0.61) | 0.64 (0.011) | −0.12 (−0.14) | −0.04 (−0.37) |
| Acropolis | 0.70 (0.007 / 0.037 / 0.057) | 0.51 / 0.78 / 0.86 | 0.69 | 0.43 (0.61) | 0.38 (0.008) | −0.03 (−0.05) | −0.01 (−0.01) |
| Angkor | 0.75 (−0.008 / 0.043 / 0.067) | 0.57 / 0.85 / 0.90 | 0.73 | 0.51 (0.68) | 0.64 (0.010) | −0.71 (−0.84) | −0.01 (−0.01) |
| Brandenburg | 0.66 (0.001 / 0.044 / 0.067) | 0.44 / 0.75 / 0.82 | 0.67 | 0.46 (0.70) | 0.45 (0.013) | −0.28 (−0.84) | −0.00 (−0.20) |
| Petronas | 0.70 (−0.002 / 0.045 / 0.062) | 0.51 / 0.80 / 0.87 | 0.69 | 0.46 (0.66) | **0.15** (0.015) | −0.17 (−1.47) | −0.02 (−0.06) |
| Ali | 0.78 (0.008 / 0.098 / 0.104) | 0.66 / 0.92 / 0.97 | 0.74 | 0.44 (0.57) | 0.79 (0.016) | **−2.33 (−1.68)** | −0.03 (−0.04) |
| Hendrix | 0.73 (0.016 / 0.082 / 0.115) | 0.60 / 0.94 / 0.99 | 0.72 | 0.49 (0.68) | 0.77 (0.016) | −1.26 (−1.62) | **−0.06 (−0.02)** |
| Berklee | 0.76 (0.000 / 0.122 / 0.134) | 0.64 / 0.91 / 0.96 | 0.75 | 0.38 (0.50) | 0.92 (0.022) | **−0.12 (−0.05)** | −0.01 (−0.00) |

**Verdict: S replicates.**
- **Pass at ≥ 0.5 and above the null p95:** 15 of 15.
- **By group:** landmarks 12 of 12, people 2 of 2, university 1 of 1.
- **Carries real bridges:** 14 of 15. All 15 have need ≥ 0.5 under our lens.

**Attention from the three readout tokens, S's softmax heads** (mean over heads):

| question | to the clue | to its last token | to "where" | to "name" | to "?" |
|---|---|---|---|---|---|
| Eiffel | 0.37 | 0.05 | 0.019 | 0.004 | 0.005 |
| Pisa | 0.42 | 0.29 | 0.021 | 0.003 | 0.005 |
| Taj | 0.43 | 0.05 | 0.016 | 0.003 | 0.004 |
| Kremlin | 0.27 | 0.27 | 0.018 | 0.004 | 0.005 |
| Sydney | 0.40 | 0.06 | 0.018 | 0.004 | 0.004 |
| Christ | 0.47 | 0.03 | 0.014 | 0.003 | 0.003 |
| Machu Picchu | 0.36 | 0.06 | 0.017 | 0.003 | 0.004 |
| Pyramids | 0.38 | 0.16 | 0.022 | 0.003 | 0.006 |
| Acropolis | 0.32 | 0.29 | 0.018 | 0.005 | 0.005 |
| Angkor | 0.37 | 0.11 | 0.015 | 0.002 | 0.004 |
| Brandenburg | 0.40 | 0.25 | 0.016 | 0.002 | 0.004 |
| Petronas | 0.37 | 0.10 | 0.018 | 0.004 | 0.004 |
| Ali | 0.35 | 0.31 | 0.005 | 0.003 | 0.003 |
| Hendrix | 0.36 | 0.20 | 0.005 | 0.003 | 0.003 |
| Berklee | 0.48 | 0.04 | 0.005 | 0.001 | 0.003 |

## Q2: does S care where the content comes from?

Each source is one token, injected with the clue's last-token dose. Each cell is T ÷ T(C1), then S's
necessity with the 20-set null's p95. "NT" means no transport (T below 0.1 × T(C1)).

| question | C1: S necessity (p95) | W "where" | M "name" | E "?" |
|---|---|---|---|---|
| Eiffel | 0.51 (0.03) | −0.33, NT | 0.19; 0.05 (0.13) | 0.70; 0.03 (0.02) |
| Pisa | 0.52 (0.04) | −0.02, NT | 0.02, NT | 0.12; 0.05 (0.02) |
| Taj | 1.41 (0.07) | −0.52, NT | 0.34; 0.04 (0.15) | 2.08; 0.03 (0.04) |
| Kremlin | 0.71 (0.03) | 0.04, NT | 0.01, NT | 0.03, NT |
| Sydney | 0.79 (0.06) | 0.24; 0.71 (0.35) | 0.09, NT | 0.39; −0.04 (0.06) |
| Christ | 0.19 (0.14) | −0.29, NT | −0.12, NT | −1.32, NT |
| Machu Picchu | 1.03 (0.06) | 0.03, NT | 0.19; −0.16 (0.12) | 0.93; −0.00 (0.07) |
| Pyramids | 0.71 (0.03) | 0.07, NT | 0.01, NT | 0.13; 0.07 (0.09) |
| Acropolis | 0.70 (0.03) | 0.03, NT | 0.01, NT | 0.06, NT |
| Angkor | 0.73 (0.04) | −0.02, NT | 0.01, NT | 0.14; 0.03 (0.07) |
| Brandenburg | 0.61 (0.02) | 0.04, NT | −0.00, NT | 0.04, NT |
| Petronas | 0.66 (0.04) | 0.04, NT | 0.00, NT | 0.08, NT |
| Ali | 0.78 (0.08) | −0.01, NT | −0.01, NT | 0.00, NT |
| Hendrix | 0.74 (0.03) | −0.05, NT | −0.01, NT | 0.02, NT |
| Berklee | 0.70 (0.10) | 0.02, NT | 0.06, NT | 0.33; −0.06 (0.07) |

**Verdicts:**
- **How much arrives: the clue receives more.** T(W) and T(M) are below 0.5 × T(C1) in all 15.
- **S's share: mixed by default, odd answer.** The rule asks for questions where both W and M carry
  transport, and none qualifies. Where one source does arrive, S's necessity for it varies widely:
  - **Sydney W:** 0.71, against 0.79 for the clue.
  - **Eiffel and Taj M, Machu Picchu M and E, Eiffel E:** at or near zero.
- **E ("?", a relay candidate)** passes on transport in 8 questions (0.12–2.08 × C1). S's necessity for
  it stays ≤ 0.07 in all 8.
- **Odd answer:** C1's S necessity is 1.41 for Taj and 1.03 for Machu Picchu (above 1), and only 0.19 for
  Christ. Christ's single last token ("statue") is not where its content sits; its full-clue necessity
  in Q1 is 0.66.

## Q4: each question's own top 10 (selection directions, exact necessity as experiment 006's B1)

| question | Jaccard with S (null p95) | top 3 own units (necessity) |
|---|---|---|
| Eiffel | 0.54 (0.18) | G22.15 0.17, G25.9 0.10, S23.8 0.09 |
| Pisa | 0.43 (0.12) | G25.9 0.10, G22.15 0.09, S23.8 0.08 |
| Taj | 0.54 (0.18) | G25.9 0.11, G22.15 0.11, S23.8 0.09 |
| Kremlin | 0.54 (0.18) | S19.2 0.14, G22.15 0.13, G18.25 0.09 |
| Sydney | 0.67 (0.18) | S27.4 0.13, G22.15 0.10, S27.6 0.10 |
| Christ | 0.54 (0.18) | S19.2 0.11, G25.9 0.11, G22.15 0.10 |
| Machu Picchu | 0.54 (0.12) | S19.2 0.15, G22.15 0.15, S23.8 0.10 |
| Pyramids | 0.67 (0.18) | G22.15 0.17, S23.8 0.13, S19.2 0.12 |
| Acropolis | 0.67 (0.18) | G22.15 0.14, S19.2 0.12, G18.25 0.09 |
| Angkor | 0.67 (0.18) | S19.2 0.18, G22.15 0.15, G25.9 0.09 |
| Brandenburg | 0.67 (0.18) | S23.8 0.14, G22.15 0.11, S19.2 0.10 |
| Petronas | 0.54 (0.12) | S23.8 0.19, G24.23 0.14, S19.2 0.12 |
| Ali | 0.43 (0.18) | S23.8 0.20, G22.15 0.15, S19.1 0.12 |
| Hendrix | 0.33 (0.18) | S23.8 0.37, S19.2 0.10, G20.4 0.10 |
| Berklee | 0.54 (0.18) | S23.8 0.25, G22.15 0.13, S19.2 0.12 |

- **Above the null in every question:** 5 to 8 of S's units are in each question's own top 10.
- **G25.9**, which is in experiment 006's top 20 but not in S, often ranks second or third.
- **Random gated-delta heads** reach at most 0.009.
- **Q1 on the bridge-free prompts** was not run.

## Deviations and notes

- **Windows:** re-measured with this repository's lens throughout, the rule fixed in config.yaml. The J++ values are
  recorded beside them.
- **Partners:** the 2 same-kind controls first, then the definition's swap words. So most questions have a
  third partner from the swaps list (often Germany or Munich).
- **Same-kind pools for the bridge measure:** countries use experiment 005's Colosseum pool; cities use experiment 005's York
  and Mozart pools merged. The question's bridge and partners are excluded.
- **Q2's "where":** the token " where" in all three templates. "name" is its first occurrence in the
  question. "?" is the question's own question mark.
- **Clean-answer nulls:** 20 sets matched in kind and layer, mean-ablated over WikiText. The table's p05
  is their 5th percentile. Bold marks the 4 main and 1 bridge-free effects beyond it.
- **Q2 and Q4 ran at the same time** on the GPU, by accident. They are independent processes with
  separate outputs; the only effect was on timing.
- **Run-time note:** the first Q3 launch failed because `run.py` had not been synced. It was rerun at once.
- **Kernel:** the reference kernel throughout, by blocking flash-linear-attention's import.
