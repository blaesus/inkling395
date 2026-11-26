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
| E1 | llama.cpp b12774 Vulkan build (`llama-server`, `llama-completion`, `-ngl 99`) | exits with code 0 after "Failed to allocate pinned memory" ×3 and the thread-pool init; no error printed. Diagnosed in E15–E19: a driver crash building cooperative-matrix pipelines |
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
| E15 | E1 again, `llama-completion -v -no-cnv --no-warmup`, 5-token prompt | loads fully onto the GPU (16.3 GiB, 49/49 layers), prints the prompt, then dies with **0xC0000409** (fail-fast) and no message. No "pinned memory" warning this time. A 1-token prompt dies the same way, and so do `-ngl 0`, `-ngl 12`, `-fa off`, `-ub 8`, and `GGML_VK_DISABLE_FUSION`, `_INTEGER_DOT_PRODUCT` or `_GRAPH_OPTIMIZE`. **Only `GGML_VK_DISABLE_COOPMAT=1` runs** |
| E16 | Which pipeline: `GGML_VK_PIPELINE_STATS=_` prints each pipeline as it is created | the crashing run's last is `contig_cpy_f16_f32`. With cooperative matrices off, the next one is `matmul_f32_f32` (an f32 weight × f32 activations matmul, more than 8 columns; Inkling has these even for one token). The process dies creating that pipeline's cooperative-matrix variant |
| E17 | Qwen3.8-27B UD-Q4_K_XL on the same build, cooperative matrices on | 5-token prompt and pp512 (**282 tok/s**) both run: K-quant cooperative-matrix matmuls build fine |
| E18 | `test-backend-ops test -b Vulkan0 -o MUL_MAT`, built from b12774 (171527522) on mss1, by weight type | **f32, f16 and q8_0 crash** (0xC0000409). f32 and f16 crash before the first case, and q8_0 on the first case past n = 8, which is the first to need the cooperative-matrix `mul_mm`. **iq4_nl passes 78/78**; f32 with `GGML_VK_DISABLE_COOPMAT=1` passes 320/320. So: AMD driver 24.20.79.01 fails creating llama.cpp's `mul_mm` cooperative-matrix pipelines for f32/f16/q8_0 weights. The model has q8_0 (attention, embeddings) and f32 (controllers, router) matrices, and Qwen's K-quants don't. Its shared arrays are `vec2`, the same shape that killed this engine's pipeline build in E13 |
| E19 | llama.cpp b12774 Vulkan with `GGML_VK_DISABLE_COOPMAT=1` (wave64, no matrix cores) | greedy text equals its CPU build's apart from one near-tie word. `llama-bench`: **pp512 427 tok/s, pp2048 352–359, tg128 31.5** (`-fa 1`; `-fa 0` within noise). `llama-server` with the chat template works: 29.6 tok/s decode. Against this engine: decode short context 38.8 vs 31.5, long prompt 435 (2,955 tokens) vs ~355 (2,048) |
| E20 | AMD display driver updated to **Adrenalin 26.11.2** (32.0.32029.2010, 2026-11-18; Vulkan driver 26.11.2 LLPC, API 1.4.359), from 32.0.12079.1014 / Vulkan 24.20.79.01. Installed driver-only with `pnputil`, live without a reboot | `test-backend-ops -o MUL_MAT` with cooperative matrices: **f32 320/320, f16 314/314, q8_0 105/105, iq4_nl 78/78**. The E18 crash is fixed |
| E21 | llama.cpp b12774 Vulkan on the new driver, cooperative matrices on (no switch) | greedy text equal to E19's. `llama-bench`: **pp512 571 tok/s, pp2048 487, tg128 34.2** (`-fa 1`); `-fa 0`: 498, 423, 33.7 |
| E22 | This engine on the new driver, unchanged binary | `--check` worst 1.2e-5; long 64 tokens **bit-identical** to the old driver's run (and still 64/64 with llama.cpp). Long prompt **483–487 tok/s** (was 435): a prefill chunk 1.007 s (was ~1.13), expert GEMMs 389 ms (was ~506). Decode unchanged: 35.8 ms of GPU a token at ~3k (attention 34%), 23–26 tok/s wall at 2,955–3,019; 38.0 tok/s short |

