# inkling2mini/win

A from-scratch engine for Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(26.4B total parameters, ~3.4B active, a looped MoE) on `mss1`. That box is a Ryzen AI MAX+ 395 with a Radeon 8060S
iGPU, running Windows 11 natively, with Vulkan compute and no ROCm. Started 2026-11-26.

## Where it stands (2026-11-26)

- **Correct.** The CPU reference, written from [the model's math](docs/model.md), matches llama.cpp b12774 on
  every greedy token tested. The GPU engine matches the CPU reference to 3e-5 relative error on the logits, with no
  intermediate off by more than 1e-3. After a 2,955-token prompt, past the 1,024-position window and relative
  extent, the GPU's 64 greedy tokens equal llama.cpp's. The first and only divergence seen (short prompt, position
  49) is a near-tie llama.cpp breaks at a 0.002-nat margin ([experiments](docs/experiments.md)).
- **Speed** on mss1:

  | | this engine | llama.cpp b12774 Vulkan¹ | llama.cpp b12774 CPU |
  |---|---|---|---|
  | decode, short context | **38.8 tok/s** | 31.5 tok/s | 10.3 tok/s |
  | decode at ~3k context | **27.3 tok/s** | | 11.2 tok/s |
  | prompt, 2,955 tokens | **435 tok/s** (batched, 512-token chunks) | ~355 tok/s (pp2048) | 71.6 tok/s |

  ¹ Only with `GGML_VK_DISABLE_COOPMAT=1`. Otherwise it crashes on mss1, because AMD's driver fails creating llama.cpp's
  cooperative-matrix matmul pipelines for f32, f16 and q8_0 weights ([E15–E19](docs/experiments.md)). The decode floor
  from the bytes is ~16 ms (~64 tok/s); at short context this engine is at 25.8 ms a token. `--profile` prints where
  the GPU time goes, per kernel group ([E11](docs/experiments.md)).
- **Not yet** ([milestones](DESIGN.md#milestones)): decode and prompt tuning (M4), the official NVFP4 checkpoint
  (M4b), the tokenizer and chat template (M5: prompts come in as token ids), and a server (M6). There is no vision and
  no drafter.

## How to use

On mss1 (Windows), from `C:\Users\andys\projects\inkling395\inkling2mini\win`:

```bat
build.cmd
build\inkling.exe --model C:\Users\andys\models\inkling-2-mini\Inkling-2-Mini-IQ4_NL.gguf ^
    --tokens 371,151451,149879,151194,149884 --n 64
build\inkling.exe --model ... --tokens-file build\long.tokens --n 64 --json out.json   rem top-5 log-probs per step
build\inkling.exe --model ... --check --tokens 371,151451,149879 --n 3                   rem GPU vs CPU, op by op
build\inkling.exe --model ... --backend cpu --tokens ...                                 rem the CPU reference
build\inkling.exe --model ... --check-prefill --tokens-file build\long.tokens --n 4      rem batched vs serial prompt
build\inkling.exe --model ... --tokens-file build\long.tokens --profile                  rem GPU time per kernel group
```

Needs the Vulkan SDK (glslc; `C:\VulkanSDK\1.4.363.1`), LLVM clang++ and VS Build Tools 2022, all installed on mss1.
From the Mac, `tools/sync.sh build.cmd` copies this tree to mss1 and builds it there. scp doesn't work to mss1,
so the copy goes as a tar over ssh.

To check against llama.cpp, start `llama-server` (CPU) on port 8090, then:

```bat
python -I ref\llama_ref.py --tokens-file build\long.tokens --n 64 --out build\llama.json
python -I ref\compare.py out.json build\llama.json
```

## Layout

| | |
|---|---|
| [DESIGN.md](DESIGN.md) | target, budgets, decisions, milestones, risks |
| [docs/model.md](docs/model.md) | the model's math as this engine computes it, the weight formats and the byte budget |
| [docs/experiments.md](docs/experiments.md) | every run, failures included |
| `engine/src/` | `gguf` (reader over a memory map), `model` (shapes, binding, the 48-visit schedule), `cpu_ref`, `engine` (Vulkan host), `vocab` (decoding), `main` (CLI) |
| `engine/shaders/` | the compute kernels (GLSL → SPIR-V). Decode: `gemv` (f32 / Q8_0 / IQ4_NL, expert-indexed), `attn`, `conv`, `mix`, `topk`, `rmsnorm`, `headnorm`, `kvstore`, `embed`, `ew`. Prompt chunks: `gemm_cm` (quantised, matrix units), `gemm` (f32), `pattn`, `prow` and `pchunk` (per-row and per-element ops) |
| `ref/` | `llama_ref.py`, `compare.py`, `make_text.py` |
| `tools/` | `gguf_dump.py` (header and tensor table, stdlib only), `sync.sh` |

Weights and outputs never go in the repo. The model is at `C:\Users\andys\models\inkling-2-mini\` on mss1, and
build outputs and run logs are in `build\`.
