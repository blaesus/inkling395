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
