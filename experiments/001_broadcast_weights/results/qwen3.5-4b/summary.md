# Part A on qwen3.5-4b

Band (workspace layers): 12–29.

## Architecture

```
{
 "num_hidden_layers": 32,
 "hidden_size": 2560,
 "intermediate_size": 9216,
 "num_attention_heads": 16,
 "num_key_value_heads": 4,
 "head_dim": 256,
 "linear_num_value_heads": 32,
 "linear_num_key_heads": 16,
 "linear_key_head_dim": 128,
 "linear_value_head_dim": 128,
 "attn_output_gate": true,
 "tie_word_embeddings": true,
 "hidden_act": "silu",
 "family": "qwen3_5",
 "full_attention_layers": [
  3,
  7,
  11,
  15,
  19,
  23,
  27,
  31
 ],
 "linear_attention_layers": [
  0,
  1,
  2,
  4,
  5,
  6,
  8,
  9,
  10,
  12,
  13,
  14,
  16,
  17,
  18,
  20,
  21,
  22,
  24,
  25,
  26,
  28,
  29,
  30
 ],
 "mlp_class": "Qwen3_5MLP",
 "mlp_dense": true,
 "block_children": {
  "0": {
   "linear_attn": "Qwen3_5GatedDeltaNet",
   "mlp": "Qwen3_5MLP",
   "input_layernorm": "Qwen3_5RMSNorm",
   "post_attention_layernorm": "Qwen3_5RMSNorm"
  },
  "3": {
   "self_attn": "Qwen3_5Attention",
   "mlp": "Qwen3_5MLP",
   "input_layernorm": "Qwen3_5RMSNorm",
   "post_attention_layernorm": "Qwen3_5RMSNorm"
  }
 },
 "lens_layers": [
  0,
  30
 ]
}
```

## A1 · MLP gain, weights only

Median gain (random = 1). Source layer l, MLP of layer l+1.

| layer | in band | J | MLP rows | random |
|---|---|---|---|---|
| 0 |  | 0.95 | 1.06 | 1.00 |
| 2 |  | 0.76 | 1.20 | 1.00 |
| 4 |  | 0.60 | 1.33 | 1.00 |
| 6 |  | 0.38 | 1.47 | 1.00 |
| 8 |  | 0.47 | 1.55 | 1.00 |
| 10 |  | 0.61 | 1.55 | 1.00 |
| 12 | yes | 0.59 | 1.70 | 1.00 |
| 14 | yes | 0.73 | 1.71 | 1.00 |
| 16 | yes | 0.97 | 1.86 | 1.00 |
| 18 | yes | 1.25 | 1.36 | 1.00 |
| 20 | yes | 0.93 | 1.31 | 1.00 |
| 22 | yes | 1.08 | 1.30 | 1.00 |
| 24 | yes | 1.05 | 1.24 | 1.00 |
| 26 | yes | 1.16 | 1.21 | 1.00 |
| 28 | yes | 1.60 | 1.14 | 1.00 |
| 29 | yes | 1.93 | 1.22 | 1.01 |

**A1 rule:** J band peak 1.93 at L29 (needs ≥ 3); MLP-row gain max in band 1.93 (needs ≤ 1.5) → **does not replicate**.

## A1c · MLP gain in context

Median gain (random = 1). Source layer l, MLP of layer l+1.

| layer | in band | J | MLP rows | random |
|---|---|---|---|---|
| 0 |  | 1.03 | 1.00 | 1.00 |
| 2 |  | 0.79 | 1.02 | 1.00 |
| 4 |  | 0.64 | 1.05 | 1.00 |
| 6 |  | 0.53 | 1.10 | 1.00 |
| 8 |  | 0.60 | 1.13 | 1.00 |
| 10 |  | 0.64 | 1.10 | 1.00 |
| 12 | yes | 0.66 | 1.12 | 1.00 |
| 14 | yes | 0.72 | 1.12 | 1.00 |
| 16 | yes | 0.80 | 1.14 | 1.00 |
| 18 | yes | 0.88 | 1.02 | 1.00 |
| 20 | yes | 0.95 | 1.05 | 1.00 |
| 22 | yes | 1.01 | 1.03 | 1.00 |
| 24 | yes | 1.03 | 1.06 | 1.00 |
| 26 | yes | 1.02 | 1.01 | 1.00 |
| 28 | yes | 1.04 | 0.98 | 1.00 |
| 29 | yes | 1.10 | 0.96 | 1.00 |

A1c (no rule): J band peak 1.10 at L29.

## A2 · Broadcast heads

Per pool and population: its broadcast heads (best ceil(5%) by worse rank, ≥ 4), median [IQR] of their gain and label preservation on that population.

| pool | population | pool size | heads | gain | label preservation |
|---|---|---|---|---|---|
| full | J | 64 | L19H0 L23H9 L19H12 L19H13 | 1.07 [1.05, 1.19] | 0.472 [0.420, 0.546] |
| full | J_rot | 64 | L27H9 L23H12 L27H13 L27H1 | 1.01 [1.01, 1.01] | 0.000 [0.000, 0.000] |
| full | mlp_rows | 64 | L15H6 L15H4 L15H10 L15H15 | 1.17 [1.12, 1.19] | 0.129 [0.093, 0.172] |
| full | random | 64 | L27H9 L19H14 L27H6 L23H0 | 1.00 [1.00, 1.00] | 0.004 [0.002, 0.006] |
| linear (approximate) | J | 448 | L16H12 L16H10 L20H3 L18H9 L20H5 L28H29 L20H29 L20H6 L28H20 L28H13 L24H25 L25H9 L22H2 L18H20 L16H14 L28H12 L29H23 L20H2 L24H4 L25H16 L17H6 L24H20 L20H7 | 1.12 [1.10, 1.17] | 0.018 [0.013, 0.023] |
| linear (approximate) | J_rot | 448 | L16H22 L16H21 L14H25 L18H14 L18H5 L14H30 L13H8 L16H12 L18H24 L12H18 L13H31 L28H15 L22H18 L29H22 L24H4 L21H6 L16H18 L26H12 L21H17 L24H17 L26H15 L25H12 L29H23 | 1.01 [1.01, 1.02] | 0.001 [0.001, 0.002] |
| linear (approximate) | mlp_rows | 448 | L16H22 L17H30 L18H31 L13H6 L18H27 L12H19 L14H22 L14H0 L18H2 L16H29 L14H5 L14H9 L12H18 L17H13 L16H23 L14H1 L13H30 L14H13 L16H16 L14H7 L14H31 L13H2 L17H17 | 1.19 [1.18, 1.23] | 0.017 [0.015, 0.021] |
| linear (approximate) | random | 448 | L12H28 L12H13 L26H11 L12H14 L22H19 L13H9 L13H22 L17H0 L22H30 L16H10 L12H18 L12H9 L21H5 L28H31 L25H31 L25H12 L18H15 L25H24 L12H7 L24H30 L16H6 L21H12 L17H19 | 1.00 [1.00, 1.00] | 0.001 [0.001, 0.002] |

A2 rule on the full pool: vs J_rot: gain above, LP above; vs mlp_rows: gain not above, LP above; vs random: gain above, LP above → **does not replicate**.

A2 rule on the linear pool: vs J_rot: gain above, LP above; vs mlp_rows: gain not above, LP not above; vs random: gain above, LP above → **does not replicate**.

**A2 verdict (judged on the full pool): does not replicate.**

## A3 · Ablating the full-attention broadcast heads

| layer | recall@25, broadcast | controls median | controls 5th pct | below 5th pct |
|---|---|---|---|---|
| 12 | 1.000 | 1.000 | 1.000 |  |
| 14 | 1.000 | 1.000 | 1.000 |  |
| 16 | 1.000 | 1.000 | 1.000 |  |
| 18 | 1.000 | 1.000 | 1.000 |  |
| 20 | 0.923 | 0.891 | 0.872 |  |
| 22 | 0.926 | 0.911 | 0.886 |  |
| 24 | 0.913 | 0.902 | 0.879 |  |
| 26 | 0.913 | 0.901 | 0.875 |  |
| 28 | 0.908 | 0.905 | 0.880 |  |
| 29 | 0.913 | 0.910 | 0.888 |  |

Top-1 next token changed at 0.061 of positions (controls median 0.062).
**A3 rule:** below the controls' 5th percentile at 0 band layers [] → **does not replicate**.

**Stop point (A1 and A2 both fail): yes.**

