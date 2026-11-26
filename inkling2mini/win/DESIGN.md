# inkling2mini/win design

The plan for an engine for Thinking Machines' Inkling 2 Mini on `mss1`, natively on Windows. The evidence behind
the numbers is in [docs/model.md](docs/model.md) (the model's math and byte budget) and
[docs/experiments.md](docs/experiments.md) (every run). Written 2026-11-26. Every decision below is revised as the
experiments land, and the revision is recorded here.

## Target

- **Model:** Inkling 2 Mini, text backbone, from `ggml-org/Inkling-2-Mini-GGUF`'s `IQ4_NL` file (17.6 GB). Routed
  experts of layers 0–19 are at IQ4_NL (imatrix), everything else Q8_0, norms and controllers f32. The
  [model page](docs/model.md) has the full description.
- **Box:** `mss1`, a Minisforum MS-S1 MAX, AMD Ryzen AI MAX+ 395 (Strix Halo). It has 32 threads and a Radeon 8060S
  iGPU (RDNA 3.5, 40 CUs), with 128 GB of LPDDR5X-8000 shared between CPU and GPU. The OS is Windows 11 24H2 with
  AMD's Vulkan driver 24.20.79.01 (Vulkan 1.3.292).
- **Workload:** one interactive session, single-stream decode latency first, prompt throughput second.

## Budgets that drive the design

| | |
|---|---|
| Weights | 17.62 GB, in system memory the GPU reads directly (heap 0, 62.6 GiB) |
| Bytes a decode token | ≈ 4.0 GB ([model.md](docs/model.md#bytes-a-token)), so a ~16 ms floor (~64 tok/s) at 256 GB/s peak |
| KV a position | f16, 4 KB per visit: 8 full-attention visits grow with context, 40 SWA visits are capped at 1,024 positions |
| Allocation limit | 2 GiB per allocation and per buffer (`maxMemoryAllocationSize`), so weights are uploaded in 1 GiB chunks |
| Published bar | none for this box. llama.cpp b12774 on it: CPU 10.3 tok/s decode, 71.6 tok/s prompt at 3k; Vulkan (driver 26.11.2) 34.2 tok/s decode, 487 tok/s prompt at 2k |

## Decisions

1. **Vulkan compute, not HIP.** AMD's Windows Vulkan driver exposes everything needed: buffer device addresses,
   int8/f16 arithmetic and storage, 64-wide subgroups, and cooperative matrices for later. glslc is the only extra
   tool. HIP for gfx1151 on Windows would add an SDK for no measured gain; revisit only if a kernel is limited by
   what Vulkan can express.
2. **No descriptor sets.** Every kernel takes up to 12 device addresses, 8 uints and 8 floats in a single 160-byte
   push block.
3. **One recorded command buffer per token.** It covers the whole 48-visit forward pass and is recorded once at
   start. What varies per token (token id, position, log scale) is read by the kernels from a step buffer the host
   writes. A step is: write, submit, wait, read logits. There is no per-token recording and no per-token
   allocation.
4. **The file's bytes, re-tiled, never requantised.** Q8_0 and IQ4_NL blocks are split at load into contiguous
   quants and f16 scales, so the kernels read aligned words. The values are the GGUF's.
5. **f32 activations, f32 accumulation, f16 KV.** This matches llama.cpp's default cache type. Unlike llama.cpp's CPU
   path, activations are not quantised to 8 bits for the matmuls.
6. **Two independent implementations, checked against each other op by op.** `cpu_ref` is plain C++ from the model
   page. `inkling --check` runs both on the same tokens and compares every named intermediate. Greedy agreement with
   llama.cpp is the outside check.
7. **Specialised.** Every shape is a compile-time constant (`model.h`). A file with other shapes, another
   architecture or a varying loop is refused at load, never guessed at.
8. **Text only for now.** No vision. The drafter (M4c) runs on the GPU beside the target.
9. **Prompts in chunks of 512, one recorded command buffer a chunk** (M3). Matmuls are GEMMs, so each weight is read
   once a chunk. Experts run as one GEMM per expert over the tokens routed to it. Attention is a tiled
   online-softmax kernel. The SWA caches are rings of 1,024 + 512 rows, so a chunk never overwrites keys its own
   first query still needs. Only the chunk's last token goes through the output head. Chunks under 4 tokens use the
   decode path, which is faster there.
10. **Prompt GEMMs on the matrix units, in f16.** Quantised weights are dequantised to f16 and multiplied on the
    cooperative-matrix (WMMA) units with f32 accumulation. The router and loop controllers stay in f32 FMA: they're
    small, and the router has near-ties (below). Decode stays f32 throughout.

## Milestones

| # | What | State |
|---|---|---|
| M0 | GGUF reader, model binding, CPU reference; greedy-identical to llama.cpp | **done** 2026-11-26 |
| M1 | GPU engine, decode path, the CPU reference's numbers to 1e-4 | **done** 2026-11-26: 3e-5, 38.8 tok/s |
| M2 | Long context: past the 1,024 window and extent, greedy-identical to llama.cpp | **done** 2026-11-26 at 2,955 tokens |
| M3 | Batched prompt processing (GEMM over a chunk of tokens, chunked attention), target ≥ 500 tok/s | **done** 2026-11-26 at **435 tok/s** (2,955 tokens), greedy-identical to llama.cpp; the last 15% to target moves to M4. 485 tok/s on driver 26.11.2 (E22) |
| M4 | Decode toward the floor: fewer barriers, fused small ops, split-K attention for long contexts (30% of a token at 1.5k); prompt GEMM occupancy and GQA-shared prompt attention | split-K, GQA-shared decode attention **done** 2026-11-26 (E24, E31, E34: chunked online softmax, 256 splits; GGUF 40.2 tok/s at 3k, 24.7 at 100K); parallel topk / mix and host overlap (E33). Left: ~1,000 small stages a token, prompt attention at 100K (~120 tok/s) |
| M4b | The official NVFP4 checkpoint (safetensors, FP4 E2M1 + FP8 scales) beside the GGUF, both profiled | **done** 2026-11-26 (E26–E33): exact NVFP4 / MXFP8 / BF16, greedy-identical to the CPU reference; 29.3 tok/s decode exact, 40.7 with `--dense-q8`; ~420–460 tok/s prompt. Activation quantisation not emulated |
| M4c | Speculative decoding with the official drafter (`mtp.safetensors`, vLLM / SGLang "DSpark": 3 layers over a block of 8 attending to target features from visits 5, 23, 41 and the final norm, then a sequential RNN Markov head; 7 drafts and greedy verification). A verify pass reads ~4× one token's expert bytes (E35) | **done** 2026-11-26 (E37–E41): verify pass at 2–8 rows and drafter both on the GPU, greedy-identical; width 4 default. Long prompt exact 32.1 → **46.8** tok/s, `--dense-q8` 43.1 → **49.4**; short prompt `--dense-q8` **57.8**. Left: the verify's expert union (~43% of it) is inherent; adaptive width |
| M5 | Tokenizer (the `inkling2` pre-tokenizer and BPE merges) and the chat template, in the engine | **in the front instead** 2026-11-26: `front/inkfront.py` uses the checkpoint's own `tokenizer.json` (HF `tokenizers`) and `chat_template.jinja` (jinja2), so the engine stays token ids in, token ids out |
| M6 | An OpenAI-compatible server on mss1, reachable from the tailnet | **done** 2026-11-26 (E43): `inkling --serve` behind `front/inkfront.py`: chat completions with streaming, tools, thinking effort, an API key; one request at a time; a prefix cache that rewinds through conv-state snapshots and wider SWA rings; speculative decoding, greedy or exact speculative sampling. On `127.0.0.1` (reached by SSH tunnel), not the tailnet |

## Risks and open questions

- **Router near-ties.** The top-8 choice has gaps as small as 1e-6 ([E9](docs/experiments.md)). Any change to
  summation order (GEMV vs GEMM, f32 vs f16, another library) flips some experts, so two correct implementations
  diverge after a few hundred tokens. Logits are only comparable op by op on short prompts. Past that, the test
  is greedy agreement and top-k closeness against llama.cpp.

- **How close to the model's true outputs.** llama.cpp is the only outside reference here, and it quantises activations
  on CPU. At 2,955 tokens the two agree on every greedy token, but their top-5 log-probabilities differ by 0.28 nats on
  average. The BF16 checkpoint through transformers would settle how much of that is llama.cpp's, but it needs
  52 GB and a torch stack that isn't installed.
- **Windows' GPU watchdog (TDR).** A submission running past ~2 s loses the device (E23). Prompt chunks are one submit a
  visit, so the longest is one full-attention visit, ~0.35 s at 100K. A single kernel must still stay well under 2 s:
  for contexts much past 100K, split `pattn` along the keys too.
- **AMD's driver and cooperative matrices.** 24.20.79.01 crashed building some cooperative-matrix pipelines: this
  engine's with vector shared arrays (E13), and llama.cpp's f32/f16/q8_0 `mul_mm` (E18). 26.11.2 fixes llama.cpp's
  (E20). E13's vector arrays are untested on it; until they are, `gemm_cm` keeps scalar shared arrays.
- **Shared memory with WSL.** The WSL VM may take up to 96 GB of the 128. With it full, Windows keeps about 30 GiB,
  enough for the 17.6 GB of weights but not much more.
