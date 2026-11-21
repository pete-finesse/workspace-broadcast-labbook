# Experiment 002 on Qwen3.5-4B: bridges first (stopped after C1)

Only C0 and C1 ran. C1 found no bridge direction, and every later step depends on the fitted direction u,
so the experiment was stopped there. C1 finished for 8 of the 9 questions; the last bystander (Halloween)
was stopped during its first fit. C1h–C4 did not run. Logs: `../../logs/qwen35_4b_c0_*.log`,
`../../logs/qwen35_4b_c1.log`.

## C0: the saved scores reproduce

All 6 positives and all 3 bystanders pass, in bfloat16 and in float32, so C1 ran in float32. The
tolerance is 0.10. Positives are checked on the drop from removing the bridge over their whole window;
bystanders, which have no saved window, on the like-for-like needed-early drop.

| question | role | P_base float32 (saved) | window | L\* | window drop | like-for-like needed-early (saved) | pass bf16 / fp32 |
|---|---|---|---|---|---|---|---|
| spider | positive | 0.885 (0.882) | 9–20 | 14 | 0.995 | 0.998 (0.999) | yes / yes |
| hockey | positive | 0.822 (0.820) | 12–20 | 16 | 0.958 | 0.928 (0.931) | yes / yes |
| york | positive | 0.905 (0.901) | 3–23 | 13 | 0.999 | 0.998 (0.998) | yes / yes |
| colosseum | positive | 0.977 (0.977) | 9–26 | 17 | 0.997 | 0.999 (0.999) | yes / yes |
| gates | positive | 0.770 (0.758) | 3–23 | 13 | 0.974 | 0.973 (0.973) | yes / yes |
| mozart | positive | 0.842 (0.841) | 3–23 | 13 | 0.988 | 0.992 (0.992) | yes / yes |
| federer | bystander | 0.894 (0.895) | 3–26 (fallback) | 14 | 0.000 | 0.092 (0.084) | yes / yes |
| mishima | bystander | 0.998 (0.998) | 3–17 (fallback) | 10 | 0.000 | 0.001 (0.001) | yes / yes |
| halloween | bystander | 0.986 (0.986) | 3–20 (fallback) | 11 | 0.005 | 0.009 (0.009) | yes / yes |

The five reach-failure questions also reproduce their saved P_base and needed-early values. On the
wide fallback window, removing the lens direction does reach two of them: triangle drops 0.87 and
fries 0.14, against 0.42 and 0.20 saved for the best 6-layer window (`c0_float32.csv`).

## C1: a negative result

**Fitting a direction whose removal makes the answer unlikely finds directions that stop the model
answering, not bridges.** The fit removes u at L\* at the edit positions and minimises log P(answer) plus
the KL on the prompt and on 50 WikiText passages (λ = 1, Adam lr 0.01, 300 steps). It ran 4 times per
question, once from the lens vector v and 3 times from random starts.

| question | role | L\* | cos(u, v) | drop from u | drop from v | bridge in u's top 10 | runs' mean abs cos | label | u's top-10 lens readout (start) |
|---|---|---|---|---|---|---|---|---|---|
| spider | positive | 14 | 0.076 | 1.000 | 0.878 | no | 0.62 | off-lens | `<\|im_end\|>`, `\n\n`, `______`, `_____` … |
| hockey | positive | 16 | 0.044 | 1.000 | 0.246 | no | 0.52 | off-lens | `<\|im_end\|>`, `\n\n`, ` **`, `<\|endoftext\|>` … |
| york | positive | 13 | 0.008 | 1.000 | 0.879 | no | 0.45 | off-lens | `<\|endoftext\|>`, `<\|im_end\|>`, `\n\n` … |
| colosseum | positive | 17 | 0.023 | 1.000 | 0.142 | no | 0.56 | off-lens | `<\|im_end\|>`, `\n\n`, `.` … |
| gates | positive | 13 | 0.041 | 1.000 | 0.626 | no | 0.44 | off-lens | ` **`, `<\|endoftext\|>`, `**`, `<\|im_end\|>` … |
| mozart | positive | 13 | 0.015 | 1.000 | 0.936 | no | 0.44 | off-lens | `<\|im_end\|>`, `\n\n` … |
| federer | bystander | 14 | 0.020 | 1.000 | 0.000 | no | 0.52 | off-lens | `<\|im_end\|>`, `<\|endoftext\|>`, `\n\n` … |
| mishima | bystander | 10 | 0.053 | 1.000 | 0.001 | no | 0.46 | off-lens | `？`, `____`, `___`, `<\|im_end\|>` … |

- **Every fit is off-lens.** |cos(u, v)| is at most 0.08, and the bridge is never in u's top-10 readout.
  The readouts are end-of-turn, end-of-text, blank-line and formatting tokens.
- **None is an answer direction.** |cos| with the answer's lens vectors is ≤ 0.12, and with its W_U rows
  ≤ 0.05.
- **The bystanders' fits remove the answer just as completely as the positives' (drop 1.00).** Removing
  their own bridge's lens vector does nothing (drops 0.000 and 0.001). So the fit finds directions that
  destroy the answer whether or not a bridge is consulted.
- **The fits drive log P(answer) to between −79 and −134** while the KL stays small: 0.02–0.19 on the
  prompt and 0.005–0.039 on WikiText (`c1_runs.csv`). The run started from v ends with |cos(u, v)| ≤ 0.19,
  so the fit leaves the lens direction.
- **The fitted directions overlap across questions** (post-hoc description, no rule). For the first four
  positives, |cos| between their u's is 0.28–0.39, even across different layers; random directions in
  d = 2560 would give about 0.02.
- **Reading:** with λ = 1, removing a single direction can make the answer arbitrarily unlikely (log P has
  no floor) at a small cost in KL. The optimum found is a generic "stop answering" component of the
  residual, not the bridge.

The fitted directions and all four runs per question are in `c1_dirs.pt` next to this file (not tracked: `.pt` files are ignored).

## Implementation notes

- Precision: fitting used TF32 matrix multiplies; the objectives and drops above are re-evaluated in plain
  float32.
- KL on the prompt is over the positions the edit can change, the answer position excluded.
- Bystanders have no bridge onset before their answer onset. Their window is layer 3 (the earliest
  positive bridge onset) to answer onset − 1.
- A file sync replaced the pod's C1 log while C1 was running. The full log was recovered from the running
  process's open file.
