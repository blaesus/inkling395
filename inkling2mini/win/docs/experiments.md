# Experiments

Every run, in order, failures included. Raw outputs are in `C:\Users\andys\projects\inkling395\inkling2mini\win\build\`
on mss1 (not in the repo). Prompts: **short**, "The capital of France is" (5 tokens:
`371,151451,149879,151194,149884`). **long**, the first 9,000 characters of CPython 3.13's `json/decoder.py`
(`ref/make_text.py json.decoder 9000`, 2,955 tokens). Both are tokenized by llama.cpp b12774's `llama-tokenize`
until M5.

The reference is llama.cpp b12774, the Windows CPU build (`-ngl 0 --device none`), run as `llama-server` and queried by
`ref/llama_ref.py`: greedy, `n_probs` 5 before sampling. `ref/compare.py` compares greedy tokens, then top-5 overlap
and log-probability differences up to the first divergence.

## 2026-11-26

| # | What | Result |
|---|---|---|
| E1 | llama.cpp b12774 Vulkan build (`llama-server`, `llama-completion`, `-ngl 99`) | exits with code 0 after "Failed to allocate pinned memory" ×3 and the thread-pool init; no error printed. Not investigated |
| E2 | llama.cpp b12774 CPU, short, 8 tokens | 14.8 tok/s prompt, 10.3 tok/s decode |
| E3 | CPU reference, short, 16 tokens | " Paris.\n\nA. Simple\nB. Compound\nC. Complex": **greedy-identical** to llama.cpp, top-5 overlap 1.000, \|Δ logprob\| mean 0.053, max 0.268. 3.1 tok/s |
| E4 | `--check` GPU vs CPU reference, short, 5 steps | logits relative error 1.7e-6 to 3.2e-5, same argmax every step, no traced intermediate above 1e-3 |
| E5 | GPU, short, 128 tokens | **38.8 tok/s** decode. Greedy-identical to llama.cpp for 49 tokens. At 49 llama.cpp's top two are 0.002 nats apart (82 −2.5977, 220 −2.5996) and the GPU's 0.115 (220 −2.508, 82 −2.623), so the near-tie flips. Top-5 overlap 0.976 on the shared prefix |
| E6 | GPU, long, 64 tokens | prompt 2,955 tokens in 95.7 s (30.9 tok/s, one token at a time); decode 27.3 tok/s at 2,955–3,019. **Greedy-identical** to llama.cpp for all 64; top-5 overlap 0.919, \|Δ logprob\| mean 0.279, max 3.90 |
| E7 | llama.cpp CPU, long, 64 tokens | prompt 71.6 tok/s, decode 11.2 tok/s |
| E8 | Batched prefill (M3), first version: chunks of 512, f32-FMA tiled GEMM (64×64), per-expert GEMMs over routed tokens, tiled online-softmax attention, SWA rings of 1,536 rows | long: **298.5 tok/s** (serial 30.7). Against serial on one engine: 5 tokens, logits within 2.4e-5 and decode after it identical |
| E9 | Why long prompts differ from serial by 5e-2 in the logits (bisected by length: clean to 36 tokens, off from 40) | per-visit comparison of layer outputs and expert ids: the first difference is token 38, visit 2, where only the 8th expert differs (94 batched, 60 serial). Their router scores are **0.091315899 / 0.091316885 batched, 0.091315650 / 0.091315353 serial**: a 1e-6 near-tie flipped by the GEMM's summation order. Not a bug, so serial logits are no reference for long prompts; llama.cpp's greedy tokens are |
| E10 | E8 against llama.cpp | long: **64/64 greedy-identical**, top-5 overlap 0.922, \|Δ logprob\| mean 0.273 (serial: 0.919, 0.279) |
| E11 | GPU timestamp profiler (`--profile`), long prompt | prefill chunk 1.25 s: expert GEMMs (IQ4_NL) 57%, attention 14%, dense Q8_0 GEMMs 13%. Decode at ~1.5k context, 34 ms: Q8_0 GEMVs 31%, **attention 30%** (one workgroup per head, 24 on 40 CUs), IQ4_NL GEMVs 24% |
| E12 | Quantised GEMMs on the matrix units (`gemm_cm`: VK_KHR_cooperative_matrix 16×16×16 f16→f32, subgroups of 32, 128×64 tiles). Router and controllers stay f32 | long: **434.7 tok/s**, still 64/64 greedy-identical to llama.cpp (top-5 0.928, mean 0.289). Against serial, logits now differ by ~1e-2 (f16 inputs) |
| E13 | Prefetching the next K step into registers; then 4- and 2-wide `f16vec` shared arrays for the matrix loads | prefetch: no change (431 tok/s). **Vector shared arrays: the pipeline build kills the process silently** (exit 9) on driver 24.20.79.01; scalar arrays kept. Both GEMMs run at ~85 G dequantised weights/s, well under what the ALU, LDS and memory budgets allow: occupancy is the next thing to look at |
| E14 | Chunks shorter than 4 tokens run serially | measured crossover: 2 tokens 0.13 s batched / 0.08 s serial; 4: 0.16 / 0.17; 8: 0.19 / 0.29; 32: 0.30 / 1.38 |

