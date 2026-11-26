# Inkling 2 Mini: the math this engine computes

Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (revision
`c9d02830`, architecture `Inkling2LoopForConditionalGeneration`), text backbone only, as served from
[ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)'s `Inkling-2-Mini-IQ4_NL.gguf`
(17,627,940,768 B, SHA-256 `cbdf3fa9…81af4`, the Hub's LFS hash, checked on mss1 2026-11-26).

The source of every rule below is llama.cpp's implementation at release `b12774`
(`src/models/inkling2.cpp`, `inkling2-loop.cpp`, `llama-graph.cpp`, `llama-kv-cache.cpp`), read as a specification;
none of its code is in this engine. The two implementations here, `engine/src/cpu_ref.cpp` (CPU) and the GPU kernels,
are each written from this page.

## Shapes

| | |
|---|---|
| Layers | 24 physical. Layers 5, 11, 17, 23 are full attention; the other 20 use a 1,024-token sliding window |
| Width | 2,304; 24 query heads, 8 KV heads (GQA 3:1), head dim 128 |
| Vocabulary | 200,058 tokens (tables padded to 201,024) |
| MoE | 128 routed experts, 8 used, intermediate 1,152; no shared expert |
| Loop | layers 6–17 form a core that runs 3 times per token: **48 layer visits**, each with its own KV and convolution caches |
| Positions | no RoPE. A learned relative-position bias carries them, plus a log-position scale on full layers |

## The weights as stored

| Tensor | Type | Note |
|---|---|---|
| `token_embd`, `output` | Q8_0 | [2304, 201024] |
| attention projections (`attn_q`, `_k`, `_v`, `_output`, `_gate`, `_rel`, `_sink_proj`, `_k/v_conv_proj`) | Q8_0 | |
| experts of layers 0–19 (`ffn_gate_up_exps`, `ffn_down_exps`) | IQ4_NL | imatrix-calibrated; `gate_up` is [2304, 2·1152, 128], gate rows first |
| experts of layers 20–23 | Q8_0 | |
| norms, clips, conv taps, router (`ffn_gate_inp`), loop controllers, depth queries | F32 | |

Q8_0: a block of 32 is an f16 scale `d` and 32 int8 `q`; `w = d·q`. IQ4_NL: an f16 `d` and 16 bytes; element `i` is
`d·kv[qs[i] & 15]`, element `i + 16` is `d·kv[qs[i] >> 4]`, with
`kv = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}`.

## One token

Notation: `rms(x) = x / sqrt(mean(x²) + 1e-6)`, `rmsγ(x) = rms(x)·γ`,
`clip_t(x) = x · t / max(|x|, t)`, `σ` the logistic function. Activations are f32 throughout.

**Input.** `x = rmsγ(embed[token])` with `token_embd_norm`.

**Schedule.** Prelude layers 0–5; then three passes over 6–17; then layers 18–23. A list `blocks` of earlier
residual streams is carried through. Pass 0 of the core starts from the prelude's output and blocks. Every later pass
restarts from those too, and gets a **bank** from the pass before: that pass's blocks after its first core block, plus
its final output. Each core layer of passes 1 and 2 then computes four **messages** (Q, K, V and FFN):
`msgs = mix(bank, bank_out; loop_msg_query)`.

**Depth mix.** `mix(states; queries)`: normalise every state with `rms` (no gain). For each query `q`, take
`softmax_s(n_s · q / sqrt(2304))` and return `Σ_s p_s · n_s`.

**Loop control** (passes 1–2, on each of the Q, K, V inputs and the FFN input):
`g = W_down · [rms(cur); rms(msg)]` (rank 64), then `out = cur − tanh(W_forget·g)·cur + tanh(W_gain·g)·msg`.

**A layer visit** (physical layer `l`, block position `ip`):

1. Attention inputs. Layer 0 uses `cur`. Every other layer mixes `blocks + [cur]` with `attn_res_query`: one query
   for SWA layers, three (Q, K, V) for full layers. Apply loop control if this is pass 1 or 2. Then normalise:
   `attn_norm` on SWA layers, separate `attn_q/k/v_inp_norm` on full layers.
2. `q = Wq·in_q`, `k = Wk·in_k`, `v = Wv·in_v`, `r = Wrel·in_q` (16 per head), `sink = Wsink·in_q` (one per head),
   `gate = Wgate·in_q`. On full layers also `dk = Wkconvproj·in_k` and `dv = Wvconvproj·in_v` (4 taps × 8 heads).
3. **Short convolution** of `k` and `v`: causal, 4 taps over `[x_{t−3}, x_{t−2}, x_{t−1}, x_t]`, weights `w[c][k]`
   with `w[c][3]` on the current input. On full layers, add the dynamic taps `Σ_lag dyn[head·4 + lag]·x_{t−lag}`.
   Add the residual and scale: `out = (x_t + conv) / sqrt(taps·(dyn ? 2 : 1) + 1)`. The convolution history (the last 3
   inputs) is per visit and per channel group: K, V, attention output, FFN output.
4. Per head: `q = clip_22.63(q ⊙ attn_q_clip)`, `k = clip_22.63(k)`, `v = rms(v)`,
   `r = clip_8(r ⊙ attn_rel_clip)`. On full layers, `q` and `r` are multiplied by
   `τ = 1 + 0.1·ln(max(1, (pos + 1)/8192))`.
5. Store `k` and `v` (f16) at this position in the visit's cache.
6. **Attention**, head `h` reading KV head `h/3`, over keys `j` at distance `d = pos − pos_j`. Keys are all earlier
   positions on full layers; on SWA layers, `d < 1024`. With `table[d] = rel_bias[d] · r_h` (0 when `d ≥ 1024`),
   the score is `s_j = q·k_j / sqrt(128) + table[d] − sink_h`, and the output is
   `Σ_j e^{s_j} v_j / (Σ_j e^{s_j} + 1)`. Subtracting the sink from every score with a zero sink logit is the same as
   a sink logit of `sink_h`.
7. `o = Wo · (attn ⊙ σ(gate))`, then the short convolution (no dynamic taps).
8. **Residual blocks** (6 layers each): if `ip % 6 == 0`, `cur` joins `blocks` and the stream restarts at `h = o`;
   otherwise `h = cur + o`.
9. FFN input: `mix(blocks + [h]; ffn_res_query)`, loop control in passes 1–2, then `rmsγ` with `ffn_norm`.
10. **Router**: `p = σ(W_router·x)` (f32). Choose the top 8 by `p + exp_probs_b`, then weight them by
    `w = p / (Σ p_top + 1e-20) · 8`.
11. **Experts**: `[g; u] = W_gate_up[e]·x`, then `a = 4·tanh(g/4)·σ(g) · 25·tanh(u/25)` (the SITU activation),
    `y = Σ_e w_e · W_down[e]·a`. Then the short convolution, and `cur = h + y`.

**Output.** `mix(blocks + [cur]; output_res_query)`, then `rmsγ` with `output_norm`, `logits = W_out·h`,
`30·tanh(logits/30)`, keeping the first 200,058.

## Bytes a token

From the file's tensor table, per token at decode:

| | GB |
|---|---|
| attention projections, 48 visits × 28.5 MB (Q8_0) | 1.37 |
| experts, 8 of 128: 44 visits of IQ4_NL layers × 35.8 MB, 4 of Q8_0 layers × 67.7 MB | 1.85 |
| loop controllers (f32), 24 visits × 9.4 MB | 0.23 |
| router (f32), 48 × 1.2 MB | 0.06 |
| output head (Q8_0) | 0.49 |
| **total** | **≈ 4.0** |

At this APU's ~256 GB/s peak (LPDDR5X-8000, 256-bit), that is a **~16 ms floor, ~64 tok/s**, before KV reads. KV reads
grow with context on the 8 full-attention visits (f16: 4 KB a position each) and stay capped on the 40 SWA visits.

## What is left out

The vision encoder (`mmproj`), the MTP / DSpark drafter (not in this GGUF), and image input.
