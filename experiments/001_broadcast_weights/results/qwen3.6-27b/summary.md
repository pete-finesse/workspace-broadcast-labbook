# Part A on qwen3.6-27b

Band (workspace layers): 24–58.

## Architecture

```
{
 "num_hidden_layers": 64,
 "hidden_size": 5120,
 "intermediate_size": 17408,
 "num_attention_heads": 24,
 "num_key_value_heads": 4,
 "head_dim": 256,
 "linear_num_value_heads": 48,
 "linear_num_key_heads": 16,
 "linear_key_head_dim": 128,
 "linear_value_head_dim": 128,
 "attn_output_gate": true,
 "tie_word_embeddings": false,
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
  31,
  35,
  39,
  43,
  47,
  51,
  55,
  59,
  63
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
  30,
  32,
  33,
  34,
  36,
  37,
  38,
  40,
  41,
  42,
  44,
  45,
  46,
  48,
  49,
  50,
  52,
  53,
  54,
  56,
  57,
  58,
  60,
  61,
  62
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
  62
 ]
}
```

## A1 · MLP gain, weights only

Median gain (random = 1). Source layer l, MLP of layer l+1.

| layer | in band | J | MLP rows | random |
|---|---|---|---|---|
| 0 |  | 1.62 | 1.26 | 1.00 |
| 2 |  | 0.98 | 1.36 | 1.00 |
| 4 |  | 0.79 | 1.35 | 1.00 |
| 6 |  | 0.70 | 1.34 | 1.00 |
| 8 |  | 0.65 | 1.51 | 1.00 |
| 10 |  | 0.91 | 1.62 | 1.00 |
| 12 |  | 0.61 | 1.67 | 1.00 |
| 14 |  | 0.84 | 1.84 | 1.00 |
| 16 |  | 1.38 | 1.71 | 1.00 |
| 18 |  | 0.58 | 1.39 | 1.00 |
| 20 |  | 0.56 | 1.39 | 1.00 |
| 22 |  | 0.52 | 1.44 | 1.00 |
| 24 | yes | 0.59 | 1.63 | 1.00 |
| 26 | yes | 0.73 | 1.74 | 1.01 |
| 28 | yes | 0.77 | 2.02 | 1.00 |
| 30 | yes | 0.82 | 2.14 | 1.00 |
| 32 | yes | 1.51 | 2.10 | 1.00 |
| 34 | yes | 0.97 | 1.36 | 1.00 |
| 36 | yes | 0.78 | 1.36 | 1.00 |
| 38 | yes | 1.04 | 1.45 | 1.00 |
| 40 | yes | 1.11 | 1.55 | 1.00 |
| 42 | yes | 0.88 | 1.50 | 1.00 |
| 44 | yes | 0.73 | 1.75 | 1.00 |
| 46 | yes | 0.83 | 1.76 | 1.00 |
| 48 | yes | 1.01 | 1.76 | 1.00 |
| 50 | yes | 1.38 | 1.34 | 1.00 |
| 52 | yes | 1.06 | 1.19 | 1.00 |
| 54 | yes | 1.26 | 1.20 | 1.00 |
| 56 | yes | 1.17 | 1.16 | 1.00 |
| 58 | yes | 1.44 | 1.17 | 1.01 |

**A1 rule:** J band peak 1.51 at L32 (needs ≥ 3); MLP-row gain max in band 2.23 (needs ≤ 1.5) → **does not replicate**.

## A1c · MLP gain in context

Median gain (random = 1). Source layer l, MLP of layer l+1.

| layer | in band | J | MLP rows | random |
|---|---|---|---|---|
| 0 |  | 1.21 | 1.07 | 1.00 |
| 2 |  | 0.97 | 1.05 | 1.00 |
| 4 |  | 0.84 | 1.07 | 1.00 |
| 6 |  | 0.82 | 1.07 | 1.00 |
| 8 |  | 0.80 | 1.10 | 1.00 |
| 10 |  | 0.85 | 1.15 | 1.00 |
| 12 |  | 0.76 | 1.18 | 1.00 |
| 14 |  | 0.86 | 1.22 | 1.00 |
| 16 |  | 0.92 | 1.22 | 1.00 |
| 18 |  | 0.74 | 1.11 | 1.00 |
| 20 |  | 0.76 | 1.09 | 1.00 |
| 22 |  | 0.69 | 1.10 | 1.00 |
| 24 | yes | 0.71 | 1.14 | 1.00 |
| 26 | yes | 0.72 | 1.16 | 1.00 |
| 28 | yes | 0.75 | 1.20 | 1.00 |
| 30 | yes | 0.80 | 1.22 | 1.00 |
| 32 | yes | 0.94 | 1.20 | 1.00 |
| 34 | yes | 0.84 | 1.04 | 1.00 |
| 36 | yes | 0.84 | 1.10 | 1.00 |
| 38 | yes | 0.89 | 1.10 | 1.00 |
| 40 | yes | 0.91 | 1.11 | 1.00 |
| 42 | yes | 0.84 | 1.10 | 1.00 |
| 44 | yes | 0.79 | 1.12 | 1.00 |
| 46 | yes | 0.83 | 1.13 | 1.00 |
| 48 | yes | 0.89 | 1.10 | 1.00 |
| 50 | yes | 0.95 | 1.00 | 1.00 |
| 52 | yes | 0.99 | 1.02 | 1.00 |
| 54 | yes | 1.02 | 1.01 | 1.00 |
| 56 | yes | 1.02 | 1.03 | 1.00 |
| 58 | yes | 1.00 | 1.01 | 1.00 |

A1c (no rule): J band peak 1.02 at L54.

## A2 · Broadcast heads

Per pool and population: its broadcast heads (best ceil(5%) by worse rank, ≥ 4), median [IQR] of their gain and label preservation on that population.

| pool | population | pool size | heads | gain | label preservation |
|---|---|---|---|---|---|
| full | J | 192 | L51H0 L39H0 L43H2 L35H3 L39H3 L39H13 L43H0 L51H1 L43H1 L51H16 | 1.18 [1.15, 1.39] | 0.522 [0.392, 0.590] |
| full | J_rot | 192 | L35H13 L27H21 L47H21 L47H10 L27H20 L31H13 L47H8 L55H12 L31H5 L35H7 | 1.01 [1.01, 1.01] | 0.000 [0.000, 0.001] |
| full | mlp_rows | 192 | L27H1 L27H2 L27H7 L31H10 L31H16 L31H12 L31H8 L43H2 L43H0 L43H7 | 1.53 [1.45, 1.56] | 0.141 [0.103, 0.163] |
| full | random | 192 | L31H4 L43H16 L27H2 L51H22 L43H2 L55H17 L55H14 L47H4 L31H10 L27H1 | 1.00 [1.00, 1.00] | 0.005 [0.003, 0.011] |
| linear (approximate) | J | 1296 | L32H18 L48H15 L32H20 L34H34 L50H30 L49H32 L48H17 L49H21 L41H7 L49H1 L52H4 L53H7 L48H20 L48H18 L50H37 L52H43 L50H38 L44H35 L36H7 L50H36 L50H19 L49H0 L49H2 L52H8 L50H20 L33H11 L52H9 L52H5 L52H11 L54H4 L41H6 L54H26 L52H42 L40H46 L52H10 L41H9 L40H37 L36H10 L54H24 L54H3 L54H5 L45H16 L50H18 L52H7 L32H23 L36H11 L40H38 L49H30 L54H22 L42H36 L56H37 L45H15 L26H24 L57H13 L57H26 L36H41 L49H23 L52H46 L57H14 L54H15 L42H12 L50H32 L36H39 L52H45 L41H8 | 1.16 [1.11, 1.27] | 0.017 [0.012, 0.022] |
| linear (approximate) | J_rot | 1296 | L24H24 L30H1 L26H32 L28H16 L32H8 L24H5 L34H33 L48H26 L30H33 L28H17 L34H23 L29H0 L25H41 L46H44 L26H14 L34H44 L25H32 L40H20 L50H44 L56H12 L36H21 L25H22 L24H9 L37H22 L26H22 L32H37 L49H45 L34H26 L24H39 L40H23 L30H20 L29H16 L37H16 L29H44 L24H22 L32H46 L36H3 L45H45 L40H0 L36H41 L58H18 L41H28 L32H39 L26H9 L25H26 L32H21 L54H7 L38H36 L46H43 L32H2 L50H27 L26H2 L24H41 L24H44 L36H36 L26H19 L44H19 L52H30 L24H12 L41H11 L37H14 L26H36 L52H46 L30H41 L56H43 | 1.02 [1.01, 1.02] | 0.001 [0.001, 0.002] |
| linear (approximate) | mlp_rows | 1296 | L29H11 L48H35 L48H24 L34H46 L26H3 L32H18 L29H9 L30H35 L32H31 L30H23 L48H33 L32H35 L29H38 L32H34 L30H12 L30H1 L34H3 L28H28 L48H43 L44H44 L32H20 L28H19 L26H12 L30H41 L25H6 L34H45 L48H34 L45H11 L25H7 L29H1 L33H19 L29H47 L34H47 L32H46 L29H33 L46H1 L49H19 L44H18 L46H0 L48H44 L46H46 L30H33 L34H40 L30H7 L32H7 L29H10 L30H46 L30H21 L48H46 L32H37 L48H6 L24H37 L49H42 L32H33 L29H28 L30H13 L30H19 L46H13 L26H45 L25H8 L45H9 L33H16 L48H0 L30H2 L34H31 | 1.28 [1.26, 1.32] | 0.016 [0.014, 0.020] |
| linear (approximate) | random | 1296 | L34H43 L36H41 L28H31 L32H22 L40H18 L50H7 L25H18 L24H39 L56H12 L49H47 L45H9 L58H39 L53H34 L29H5 L50H23 L24H28 L52H8 L42H43 L49H14 L32H35 L36H21 L38H8 L28H18 L26H36 L29H10 L29H6 L33H26 L49H26 L34H24 L33H40 L53H18 L33H24 L44H23 L58H20 L41H33 L25H45 L40H34 L46H9 L50H3 L44H16 L28H43 L28H36 L46H17 L34H10 L41H13 L28H8 L24H6 L24H11 L53H44 L41H16 L44H31 L52H45 L40H19 L37H1 L37H9 L29H47 L42H38 L53H47 L36H28 L41H41 L56H18 L48H42 L56H35 L58H34 L30H6 | 1.00 [1.00, 1.00] | 0.001 [0.001, 0.002] |

A2 rule on the full pool: vs J_rot: gain above, LP above; vs mlp_rows: gain not above, LP above; vs random: gain above, LP above → **does not replicate**.

A2 rule on the linear pool: vs J_rot: gain above, LP above; vs mlp_rows: gain not above, LP not above; vs random: gain above, LP above → **does not replicate**.

**A2 verdict (judged on the full pool): does not replicate.**

## A3 · Ablating the full-attention broadcast heads

| layer | recall@25, broadcast | controls median | controls 5th pct | below 5th pct |
|---|---|---|---|---|
| 24 | 1.000 | 1.000 | 1.000 |  |
| 26 | 1.000 | 1.000 | 1.000 |  |
| 28 | 1.000 | 1.000 | 1.000 |  |
| 30 | 1.000 | 1.000 | 1.000 |  |
| 32 | 1.000 | 1.000 | 1.000 |  |
| 34 | 1.000 | 1.000 | 1.000 |  |
| 36 | 0.960 | 0.974 | 0.938 |  |
| 38 | 0.960 | 0.974 | 0.947 |  |
| 40 | 0.939 | 0.942 | 0.925 |  |
| 42 | 0.940 | 0.946 | 0.935 |  |
| 44 | 0.927 | 0.936 | 0.917 |  |
| 46 | 0.927 | 0.936 | 0.917 |  |
| 48 | 0.929 | 0.934 | 0.917 |  |
| 50 | 0.935 | 0.939 | 0.925 |  |
| 52 | 0.921 | 0.922 | 0.906 |  |
| 54 | 0.924 | 0.928 | 0.915 |  |
| 56 | 0.925 | 0.930 | 0.919 |  |
| 58 | 0.923 | 0.929 | 0.916 |  |

Top-1 next token changed at 0.051 of positions (controls median 0.044).
**A3 rule:** below the controls' 5th percentile at 0 band layers [] → **does not replicate**.

**Stop point (A1 and A2 both fail): yes.**

