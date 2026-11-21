# Part A on qwen3-14b

Band (workspace layers): 15–36.

## Architecture

```
{
 "num_hidden_layers": 40,
 "hidden_size": 5120,
 "intermediate_size": 17408,
 "num_attention_heads": 40,
 "num_key_value_heads": 8,
 "head_dim": 128,
 "tie_word_embeddings": false,
 "hidden_act": "silu",
 "family": "qwen3",
 "full_attention_layers": [
  0,
  1,
  2,
  3,
  4,
  5,
  6,
  7,
  8,
  9,
  10,
  11,
  12,
  13,
  14,
  15,
  16,
  17,
  18,
  19,
  20,
  21,
  22,
  23,
  24,
  25,
  26,
  27,
  28,
  29,
  30,
  31,
  32,
  33,
  34,
  35,
  36,
  37,
  38,
  39
 ],
 "linear_attention_layers": [],
 "mlp_class": "Qwen3MLP",
 "mlp_dense": true,
 "block_children": {
  "0": {
   "self_attn": "Qwen3Attention",
   "mlp": "Qwen3MLP",
   "input_layernorm": "Qwen3RMSNorm",
   "post_attention_layernorm": "Qwen3RMSNorm"
  }
 },
 "lens_layers": [
  0,
  38
 ]
}
```

## A1 · MLP gain, weights only

Median gain (random = 1). Source layer l, MLP of layer l+1.

| layer | in band | J | MLP rows | random |
|---|---|---|---|---|
| 0 |  | 1.49 | 1.45 | 0.99 |
| 2 |  | 1.40 | 1.96 | 1.00 |
| 4 |  | 0.88 | 1.39 | 1.01 |
| 6 |  | 0.98 | 1.25 | 1.00 |
| 8 |  | 0.78 | 1.47 | 1.00 |
| 10 |  | 0.88 | 1.29 | 1.00 |
| 12 |  | 1.03 | 1.80 | 1.00 |
| 14 |  | 0.85 | 1.66 | 1.00 |
| 15 | yes | 0.80 | 1.79 | 1.00 |
| 16 | yes | 0.92 | 1.78 | 1.00 |
| 18 | yes | 1.38 | 1.70 | 0.99 |
| 20 | yes | 1.35 | 1.72 | 0.99 |
| 22 | yes | 1.04 | 1.70 | 1.00 |
| 24 | yes | 1.07 | 1.51 | 1.00 |
| 26 | yes | 1.02 | 1.39 | 1.00 |
| 28 | yes | 1.13 | 1.21 | 1.00 |
| 30 | yes | 1.13 | 1.11 | 1.00 |
| 32 | yes | 1.26 | 1.08 | 1.00 |
| 34 | yes | 1.47 | 1.14 | 1.00 |
| 36 | yes | 1.99 | 1.21 | 1.00 |

**A1 rule:** J band peak 1.99 at L36 (needs ≥ 3); MLP-row gain max in band 1.96 (needs ≤ 1.5) → **does not replicate**.

## A1c · MLP gain in context

Median gain (random = 1). Source layer l, MLP of layer l+1.

| layer | in band | J | MLP rows | random |
|---|---|---|---|---|
| 0 |  | 1.28 | 1.17 | 1.00 |
| 2 |  | 1.25 | 1.35 | 1.00 |
| 4 |  | 1.11 | 1.14 | 1.00 |
| 6 |  | 1.25 | 1.06 | 1.00 |
| 8 |  | 0.84 | 1.06 | 1.00 |
| 10 |  | 0.82 | 1.05 | 1.00 |
| 12 |  | 1.04 | 1.11 | 1.00 |
| 14 |  | 0.78 | 1.10 | 1.00 |
| 15 | yes | 0.85 | 1.09 | 1.00 |
| 16 | yes | 0.92 | 1.10 | 1.00 |
| 18 | yes | 1.00 | 1.10 | 1.00 |
| 20 | yes | 1.00 | 1.09 | 1.00 |
| 22 | yes | 1.00 | 1.10 | 1.00 |
| 24 | yes | 0.97 | 1.09 | 1.00 |
| 26 | yes | 0.99 | 1.05 | 1.00 |
| 28 | yes | 1.01 | 1.01 | 1.00 |
| 30 | yes | 1.03 | 0.99 | 1.00 |
| 32 | yes | 1.01 | 1.00 | 1.00 |
| 34 | yes | 1.03 | 1.00 | 1.00 |
| 36 | yes | 1.12 | 0.97 | 1.00 |

A1c (no rule): J band peak 1.12 at L36.

## A2 · Broadcast heads

Per pool and population: its broadcast heads (best ceil(5%) by worse rank, ≥ 4), median [IQR] of their gain and label preservation on that population.

| pool | population | pool size | heads | gain | label preservation |
|---|---|---|---|---|---|
| full | J | 880 | L21H33 L26H31 L24H21 L26H33 L28H5 L29H17 L24H24 L26H10 L28H6 L26H12 L26H30 L26H14 L17H18 L30H6 L28H7 L32H30 L32H31 L24H7 L31H31 L26H32 L31H33 L32H33 L32H4 L30H7 L26H29 L23H17 L26H27 L26H25 L18H8 L26H13 L20H4 L32H2 L23H18 L23H24 L23H19 L18H7 L21H31 L35H27 L31H18 L29H28 L31H15 L25H3 L23H23 L17H28 | 1.49 [1.29, 1.56] | 0.229 [0.173, 0.343] |
| full | J_rot | 880 | L18H38 L15H31 L22H25 L18H0 L23H34 L22H11 L16H33 L26H21 L15H11 L16H2 L17H20 L20H33 L21H22 L18H31 L23H33 L17H38 L23H29 L29H39 L24H11 L28H20 L15H22 L23H31 L18H4 L22H26 L17H39 L31H32 L17H1 L29H38 L18H3 L17H28 L15H27 L36H8 L24H36 L21H17 L20H30 L26H20 L15H21 L21H24 L17H16 L16H4 L21H19 L26H35 L18H30 L15H36 | 1.02 [1.01, 1.03] | 0.001 [0.000, 0.001] |
| full | mlp_rows | 880 | L23H4 L18H37 L18H38 L16H25 L16H29 L15H17 L15H19 L15H7 L20H3 L16H31 L16H32 L34H25 L18H39 L15H1 L17H21 L16H13 L16H12 L17H20 L17H36 L15H4 L17H23 L17H38 L24H32 L16H23 L18H12 L17H2 L18H9 L17H1 L16H20 L20H2 L26H8 L16H34 L20H33 L26H1 L26H9 L17H31 L20H34 L20H36 L17H13 L20H35 L24H30 L17H33 L18H8 L18H33 | 1.27 [1.24, 1.31] | 0.100 [0.077, 0.148] |
| full | random | 880 | L29H28 L31H3 L27H28 L32H31 L25H36 L19H35 L19H37 L27H30 L18H16 L25H32 L16H12 L27H29 L21H38 L29H27 L22H17 L25H35 L28H35 L27H8 L22H10 L29H34 L21H35 L27H34 L29H31 L31H31 L33H34 L15H14 L25H6 L25H10 L24H17 L15H12 L23H9 L28H37 L32H23 L21H39 L18H19 L31H9 L16H25 L24H37 L34H1 L22H25 L16H27 L32H2 L24H24 L22H18 | 1.00 [1.00, 1.00] | 0.005 [0.003, 0.008] |

A2 rule on the full pool: vs J_rot: gain above, LP above; vs mlp_rows: gain above, LP above; vs random: gain above, LP above → **replicates**.

**A2 verdict (judged on the full pool): replicates.**

## A3 · Ablating the full-attention broadcast heads

| layer | recall@25, broadcast | controls median | controls 5th pct | below 5th pct |
|---|---|---|---|---|
| 15 | 1.000 | 1.000 | 1.000 |  |
| 16 | 1.000 | 1.000 | 1.000 |  |
| 18 | 0.768 | 0.927 | 0.866 | yes |
| 20 | 0.775 | 0.889 | 0.860 | yes |
| 22 | 0.759 | 0.871 | 0.827 | yes |
| 24 | 0.729 | 0.856 | 0.815 | yes |
| 26 | 0.682 | 0.847 | 0.817 | yes |
| 28 | 0.750 | 0.858 | 0.831 | yes |
| 30 | 0.781 | 0.859 | 0.839 | yes |
| 32 | 0.792 | 0.859 | 0.840 | yes |
| 34 | 0.793 | 0.860 | 0.843 | yes |
| 36 | 0.802 | 0.868 | 0.848 | yes |

Top-1 next token changed at 0.145 of positions (controls median 0.087).
**A3 rule:** below the controls' 5th percentile at 19 band layers [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36] → **replicates**.

## Extra (labelled; no verdict): the paper's 1% broadcast heads

| pool | population | heads | gain | label preservation |
|---|---|---|---|---|
| full | J | L21H33 L26H31 L24H21 L26H33 L28H5 L29H17 L24H24 L26H10 L28H6 | 1.56 [1.54, 1.59] | 0.465 [0.349, 0.531] |
| full | J_rot | L18H38 L15H31 L22H25 L18H0 L23H34 L22H11 L16H33 L26H21 L15H11 | 1.03 [1.02, 1.04] | 0.001 [0.001, 0.001] |
| full | mlp_rows | L23H4 L18H37 L18H38 L16H25 L16H29 L15H17 L15H19 L15H7 L20H3 | 1.36 [1.32, 1.43] | 0.152 [0.140, 0.176] |
| full | random | L29H28 L31H3 L27H28 L32H31 L25H36 L19H35 L19H37 L27H30 L18H16 | 1.00 [1.00, 1.00] | 0.006 [0.005, 0.013] |

1% heads, full pool: vs J_rot: gain above, LP above; vs mlp_rows: gain above, LP above; vs random: gain above, LP above

### Extra: A3 with the 1% heads

| layer | recall@25, broadcast | controls median | controls 5th pct | below 5th pct |
|---|---|---|---|---|
| 15 | 1.000 | 1.000 | 1.000 |  |
| 16 | 1.000 | 1.000 | 1.000 |  |
| 18 | 1.000 | 1.000 | 1.000 |  |
| 20 | 1.000 | 1.000 | 1.000 |  |
| 22 | 0.944 | 0.965 | 0.883 |  |
| 24 | 0.898 | 0.933 | 0.835 |  |
| 26 | 0.889 | 0.912 | 0.882 |  |
| 28 | 0.895 | 0.918 | 0.897 | yes |
| 30 | 0.903 | 0.925 | 0.906 | yes |
| 32 | 0.910 | 0.932 | 0.913 | yes |
| 34 | 0.910 | 0.933 | 0.912 | yes |
| 36 | 0.912 | 0.936 | 0.915 | yes |

Top-1 next token changed at 0.060 of positions (controls median 0.045).
**A3 rule:** below the controls' 5th percentile at 9 band layers [28, 29, 30, 31, 32, 33, 34, 35, 36] → **replicates**.

**Stop point (A1 and A2 both fail): no.**

