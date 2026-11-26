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

  | | this engine | llama.cpp b12774 Vulkan | llama.cpp b12774 CPU |
  |---|---|---|---|
  | decode, short context | **42.3 tok/s** | 34.2 tok/s | 10.3 tok/s |
  | decode at ~3k context | **40.2 tok/s** | | 11.2 tok/s |
  | prompt, 2,955 tokens | **517 tok/s** (batched, 512-token chunks) | 487 tok/s (pp2048) | 71.6 tok/s |
  | prompt, 100,000 tokens | **138.7 tok/s** (721 s) | 62.1 tok/s (1,610 s) | |
  | decode at 100K context | **24.7 tok/s** | 13.1 tok/s | |

  The official checkpoint (NVFP4 + MXFP8 experts, BF16 elsewhere; `--model <its directory>`) reads ~40% more bytes per
  token than the GGUF. Exact, it runs at 29.3 tok/s short decode, 28.4 at 3k and ~420 tok/s on the long prompt,
  greedy-identical to the CPU reference. With `--dense-q8` (attention and output head in Q8_0, experts exact) it runs
  at 41.2 / 39.8 tok/s, as fast as the GGUF and closer to the official weights than the GGUF is
  ([E26–E35](docs/experiments.md)).

  Speculative decoding with the official drafter (`--spec <mtp.safetensors>`, official checkpoint): the drafter
  proposes 3 tokens on the GPU (~10 ms) and one verify pass checks them, greedy-identical to plain decode. Long
  prompt: exact **46.8 tok/s** (plain 32.1), `--dense-q8` **49.4** (43.1); a 130-token prompt with `--dense-q8`
  **57.8** ([E37–E41](docs/experiments.md)).

  On AMD's driver 26.11.2 (2026-11-26). The older driver, 24.20.79.01, crashed llama.cpp's Vulkan matmuls
  ([E15–E22](docs/experiments.md)). The decode floor
  from the bytes is ~16 ms (~64 tok/s); at short context this engine is at 25.8 ms a token. `--profile` prints where
  the GPU time goes, per kernel group ([E11](docs/experiments.md)).
- **Not yet** ([milestones](DESIGN.md#milestones)): decode and prompt tuning (M4), the tokenizer and chat template
  (M5: the engine takes token ids; the front tokenizes). There is no vision.
- **Served** (M6): `front/inkfront.py`, an OpenAI-compatible API in front of `inkling --serve` ([below](#the-server)).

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
build\inkling.exe --model ... --tokens-file build\l100k.tokens --ctx 100096 --n 64          rem 100K context (E25)
build\inkling.exe --model C:\Users\andys\models\inkling-2-mini-tm --tokens ...              rem the official checkpoint
build\inkling.exe --model C:\Users\andys\models\inkling-2-mini-tm --nvfp4-as-mxfp4 ...      rem its NVFP4 as MXFP4 (E29)
build\inkling.exe --model C:\Users\andys\models\inkling-2-mini-tm --dense-q8 ...            rem dense weights as Q8_0 (E32)
build\inkling.exe --model C:\Users\andys\models\inkling-2-mini-tm --dense-q8 --spec C:\Users\andys\models\inkling-2-mini-tm\mtp.safetensors ...   rem speculative (E41; --spec-width, --draft-cpu, --draft-compare)
```

### The server

`inkling --serve` keeps the model loaded and takes requests as JSON lines of token ids on stdin
(`engine/src/serve.cpp`). `front/inkfront.py` puts an OpenAI-compatible API in front of it: it starts the
engine, owns the tokenizer and chat template (the checkpoint's own files), the API key and HTTP.

```bat
python -m venv venv && venv\Scripts\python -m pip install -r front\requirements.txt
venv\Scripts\python front\inkfront.py --engine build\inkling.exe --model C:\Users\andys\models\inkling-2-mini-tm ^
    --spec C:\Users\andys\models\inkling-2-mini-tm\mtp.safetensors --ctx 131072 --port 8395 --key-file api-key
venv\Scripts\python front\smoke.py --url http://127.0.0.1:8395 --key-file api-key       rem models, key, thinking, tools, streaming
```

- `POST /v1/chat/completions`: `stream`, `tools`, `reasoning_effort` (`none` … `max`, or
  `chat_template_kwargs.thinking: false`; reasoning comes back in `reasoning_content`), `temperature` (default the
  model's 1.0; 0 is greedy), `top_p`, `top_k`, `seed`, `stop`, `max_tokens`. `GET /v1/models`, `GET /health`.
- One request at a time. The last conversation stays cached: a request sharing a prefix with it rewinds to the
  latest snapshot inside the prefix (every 512 prompt positions, one before the prompt's end, every 256 generated
  tokens), up to ~8,200 positions back (`--rewind`, each 160 KB of ring), and runs only the rest.
- With the drafter, decoding is speculative: greedy exactly as plain decode, and at temperature > 0 exact
  speculative sampling (a draft d is kept with probability p(d), else the token is drawn from p without d).
- It listens on the addresses given (`--host`, default `127.0.0.1`) and refuses a wildcard. Logs carry sizes and
  timings, never content.
- On mss1 it runs from `%USERPROFILE%\inkfront` as the scheduled task `inkfront` (`front/run.cmd`); after a build,
  `powershell -ExecutionPolicy Bypass -File front\restart.ps1` reinstalls and restarts it.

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
| `engine/src/` | `gguf` (reader over a memory map), `official` (the safetensors checkpoint, imported as GGUF; `json.h`), `model` (shapes, binding, the 48-visit schedule), `cpu_ref`, `engine` (Vulkan host: decode, prompt chunks, the verify pass, the GPU drafter), `draft` (the drafter's file and its CPU reference), `serve` (`--serve`, the engine behind the front), `vocab` (decoding), `main` (CLI) |
| `engine/shaders/` | the compute kernels (GLSL → SPIR-V). Decode: `gemv` (f32 / Q8_0 / IQ4_NL, expert-indexed), `attn_split` + `attn_merge` (split along the keys), `conv`, `mix`, `topk`, `rmsnorm`, `headnorm`, `kvstore`, `embed`, `ew`. Prompt chunks: `gemm_cm` (quantised, matrix units), `gemm` (f32), `pattn`, `prow` and `pchunk` (per-row and per-element ops). Verify: `gemv` and `attn_split` in their row modes, `argmax`. Drafter: `draft` |
| `front/` | `inkfront.py` (the OpenAI-compatible front-end), `smoke.py` (its checks), `install.cmd`, `run.cmd`, `restart.ps1` (mss1's deployment) |
| `ref/` | `llama_ref.py`, `compare.py`, `make_text.py` |
| `tools/` | `gguf_dump.py` (header and tensor table, stdlib only), `sync.sh` |

Weights and outputs never go in the repo. The model is at `C:\Users\andys\models\inkling-2-mini\` on mss1, and
build outputs and run logs are in `build\`.
