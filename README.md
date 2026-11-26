# inkling395

From-scratch inference engines for Thinking Machines' Inkling models on the AMD Ryzen AI MAX+ 395 (Strix Halo).
Each directory is one configuration (a model, a box, an OS) and is specialised to it: speed over generality. Each is
self-contained, with its own engine, tools and docs, and its README is its index.

| Configuration | Model | Box | State |
|---|---|---|---|
| [inkling2mini/win](inkling2mini/win/) ([how to use](inkling2mini/win/README.md#how-to-use)) | Inkling 2 Mini, text, from ggml-org's IQ4_NL GGUF | `mss1`, Radeon 8060S through Vulkan, Windows 11 | **decode working (2026-11-26)**: greedy-identical to llama.cpp to 2,955 tokens, 38.8 tok/s decode (llama.cpp CPU 10.3); prompt processing still one token at a time |

Where to read, inside a configuration:

- `README.md`: where it stands, how to build and run, the layout;
- `DESIGN.md`: the decisions, budgets and milestones;
- `docs/`: what was measured and learned, with the evidence.

Large data (weights, logs, run outputs) never goes in the repo; each configuration's README says where it lives.

## Licence

The code is under the MIT licence ([LICENSE](LICENSE)). Third-party material is listed in [NOTICE](NOTICE). No model
weights are included.
