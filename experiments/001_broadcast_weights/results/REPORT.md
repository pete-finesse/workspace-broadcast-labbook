# Experiment 001: weight measures of broadcast on three Qwen models

Do MLP blocks amplify J-lens directions, and does a small set of attention heads relay them?
These are the weight measures of §4.3 of *Verbalizable Representations Form a Global Workspace in
Language Models*, applied to Qwen3.5-4B and Qwen3.6-27B (hybrid: 3 of 4 layers linear attention)
and to Qwen3-14B (standard attention in every layer). Per-model details are in each folder's
`summary.md` and `verdicts.json`; raw numbers are in the CSVs.

## Result in one table

| | Qwen3.5-4B (hybrid) | Qwen3.6-27B (hybrid) | Qwen3-14B (dense) | paper |
|---|---|---|---|---|
| band (workspace layers) | 12–29 | 24–58 | 15–36 | L38–92 of 100 |
| A1 J gain, band peak (weights only) | 1.93 (L29) | 1.51 (L32) | 1.99 (L36) | ≈ 10 |
| A1 MLP-row gain, band max | 1.93 | 2.23 | 1.96 | ≈ 1 |
| **A1 verdict** | fail | fail | fail | |
| A1c J gain, band peak (in context) | 1.10 | 1.02 | 1.12 | — |
| A2 pool (heads, broadcast heads) | 64 full, 4 | 192 full, 10 | 880, 44 | |
| A2 J heads: gain / label preservation | 1.07 / 0.47 | 1.18 / 0.52 | 1.49 / 0.23 | |
| A2 MLP-row heads: gain / label preservation | 1.17 / 0.13 | 1.53 / 0.14 | 1.27 / 0.10 | |
| **A2 verdict** | fail (gain vs MLP rows) | fail (gain vs MLP rows) | **replicates** | J separates on both |
| A3 band layers below the controls' 5th percentile | 0 | 0 | 19 of 19 affected | |
| A3 lowest recall@25: J heads / lowest control set | 0.904 / 0.799 | 0.919 / 0.886 | 0.682 / 0.792 | 0.67 vs 0.86 |
| A3 top-1 changed: J heads / controls' median | 0.061 / 0.062 | 0.051 / 0.044 | 0.145 / 0.087 | 0.05 / 0.02 |
| **A3 verdict** | fail | fail | **replicates** | |

**Reading.**
- **MLP amplification (A1, A1c) is absent in all three models.** J-lens vectors are not
  amplified by the next MLP. Their gain is below or near 1 through most of the band and rises
  only at its end (1.5–2×). MLP output-weight rows, the paper's flat control, are amplified more
  (up to 1.9–2.2×). In context, J stays within 1.12× of random everywhere in the band.
- **Head relay (A2, A3) appears only in the dense model.** On Qwen3-14B, the heads selected for
  J beat every control population on both OV metrics. Zeroing them lowers band lens recall far
  more than zeroing layer-matched random heads (0.68–0.80 against a control median of 0.85–0.93
  at every affected layer), close to the paper's 0.67. On both hybrids, J's heads copy J labels
  very faithfully (label preservation ≈ 0.5, more than any control), but their OV gain is lower
  than that of the MLP-row population's heads. Zeroing them disturbs the lens readout no more
  than zeroing random heads from the same layers.

## Architectures (read from each config)

| | Qwen3.5-4B | Qwen3.6-27B | Qwen3-14B |
|---|---|---|---|
| layers / d_model | 32 / 2560 | 64 / 5120 | 40 / 5120 |
| MLP | dense SwiGLU, 9,216 | dense SwiGLU, 17,408 | dense SwiGLU, 17,408 |
| mixture of experts | no | no | no |
| softmax-attention layers | 3, 7, …, 31 (8) | 3, 7, …, 63 (16) | all 40 |
| query / KV heads, head_dim | 16 / 4, 256 | 24 / 4, 256 | 40 / 8, 128 |
| attention output gate | yes | yes | no |
| other layers | gated delta rule: 32 value heads, 16 key heads, dim 128, conv1d, gated norm | same, 48 value heads | — |
| tied embeddings | yes | no | no |
| J-lens layers | 0–30 (n = 1,000 prompts) | 0–62 (n = 1,000) | 0–38 (615 prompts) |
| weights dtype in these runs | float32 | bfloat16 | bfloat16 |

## Method

All measures compute in float32 from copies of each layer's weights, whatever the dtype the model
was loaded in.

- **Lens vector** of token t at layer l: v = J_lᵀ (g ⊙ W_U[t]), unit-normalised, with g the gain of
  the final norm.
- **Populations** (2,000 unit directions each, fixed seeds):
  - **J:** lens vectors of a uniform sample of vocabulary tokens whose text contains a letter, with
    special tokens removed (`samples_<model>.json`; the two hybrids share a tokenizer and so the
    same token ids and passages; Qwen3-14B's are drawn with the same seeds from its own vocabulary).
  - **J_rot:** J under one fixed Haar-random rotation.
  - **MLP rows:** the output-weight rows of a fixed sample of 2,000 neurons.
  - **random:** isotropic random directions. A second, independent random set R0 is the normaliser.
- **A1, MLP gain (weights only):** ‖MLP_{l+1}(v)‖ with the block's own pre-norm, divided by the
  median over R0. Medians are reported per source layer l.
- **A1c, MLP gain in context:** the mean over 4,000 real positions of ‖J_MLP(h)·v‖ (exact
  Jacobian-vector products at the residual the MLP reads), divided by the median of the same over
  R0. The positions are 200 passages × 20 positions (positions 8–127).
- **A2, OV metrics:** for each head, W_OV = W_O,h W_V,h, using the shared V block under GQA and the
  attention input norm's gain. A head at layer l reads the residual after block l−1, so its
  populations are taken at l−1.
  - Gain = the mean ‖W_OV v‖ over the population, divided by the head's mean on R0.
  - Label preservation = the mean reciprocal rank of cos(W_OV vᵢ, vᵢ) among {cos(W_OV vᵢ, vⱼ)},
    minus the same on R0.
  - Selection: heads are ranked on each metric, scored by their worse rank, and the best
    ceil(5%) are kept (at least 4).
  - On the hybrids, softmax-attention heads and gated-delta heads form separate pools. The
    gated-delta OV map ignores the state update, conv and gated norm, so that pool is approximate;
    the verdict is judged on the softmax pool. The output gate is not part of W_OV.
- **A3, ablation:** zero J's softmax-pool broadcast heads (their slice at the output projection's
  input, after the gate) at every position of the 200 passages.
  - Recall@25 of the band-layer lens readouts at the 20 sampled positions per passage, against the
    clean run.
  - Share of all positions whose top-1 next token changes.
  - Controls: 20 random head sets matched in layer and size.
- **Rules, fixed before running:**
  - A1 passes if the J band peak is ≥ 3 and the MLP-row gain is ≤ 1.5 at every band layer.
  - A2 passes if the medians of both metrics for J's heads lie above the 75th percentile of every
    control population's heads.
  - A3 passes if recall is below the controls' 5th percentile at one band layer or more.
- **Band:** the paper's L38–92 of 100, mapped by depth. It was not measured on these models.
- **Text:** WikiText-103 validation, read with pyarrow 26.0.1. The split has only 60 articles of
  at least 128 tokens, so the passages are a seeded sample of 200 consecutive non-overlapping
  128-token article chunks (about 2,015 available).

## Labelled extras and checks (no verdict changed by them)

- **Paper's 1% on Qwen3-14B** (9 heads, L21–L29): gain 1.56, label preservation 0.47, above every
  control on both metrics. Zeroing them lowers recall below the controls' 5th percentile at 9 band
  layers (28–36); top-1 changed 0.060 against 0.045.
- **English whole-word tokens on Qwen3.5-4B** (`qwen3.5-4b/posthoc_english/`): A1 and A2 rerun
  with 2,000 tokens matching `' [A-Za-z]{3,}'`, because the main sample is mostly multilingual
  fragments. Same verdicts: J peak 2.15, the same four J broadcast heads.
- **J-population diagnostic on Qwen3.5-4B** (`qwen3.5-4b/posthoc_diag.csv`):
  - The pre-norm's eps is 0.3% of 1/d, so a unit direction is normalised like a real residual's
    direction; scale and eps don't affect A1.
  - J vectors share a mean direction (mean pairwise cosine 0.13–0.20 early, 0.06 late).
    Projecting it out raises band gain to at most 1.87.
  - Weighted by the next MLP's pre-norm gain², J's energy is 0.52–0.76 of a random vector's at
    layers 4–14 and about 1.0 from L22. That accounts for part of the below-1 gains early in the
    network.

## Possible artefacts in A1

- The weights-only gain evaluates the MLP at a residual consisting only of v. Real residuals carry
  other content and a few massive-activation dimensions, so the SiLU gates sit at a different
  operating point. A1c measures at real residuals instead, and J is still not amplified (≤ 1.12×).
- Lens quality and band placement are open. The lenses are average Jacobians from 615–1,000
  WikiText prompts, and the depth-mapped band was not measured on these models. The only rise in
  J gain is at the band's end in all three.
- MLP-row directions being amplified 1.3–2.2× is the opposite of the paper's ≈ 1 and is not
  explained here.
