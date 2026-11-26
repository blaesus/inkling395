#!/usr/bin/env python3
"""Ask a running llama-server for the greedy continuation of a token prompt, with top log-probabilities.

    python -I llama_ref.py --url http://127.0.0.1:8090 --tokens 371,151451 --n 16 --top 5 --out ref.json

Writes the same JSON shape as `inkling --json`: prompt, tokens, top ([[id, logprob], ...] per position).
The log-probabilities are the model's own (n_probs before sampling), so they compare with the engine's.
"""
import argparse
import json
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--tokens", help="comma-separated prompt token ids")
    ap.add_argument("--tokens-file")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=600, help="seconds; a 100K prompt needs more")
    a = ap.parse_args()
    src = open(a.tokens_file, encoding="utf-8").read() if a.tokens_file else a.tokens
    prompt = [int(t) for t in src.replace("[", "").replace("]", "").split(",") if t.strip()]
    body = {
        "prompt": prompt, "n_predict": a.n, "n_probs": a.top, "post_sampling_probs": False,
        "temperature": 0.0, "top_k": 1, "samplers": ["top_k"], "cache_prompt": False,
        "return_tokens": True, "stream": False,
    }
    req = urllib.request.Request(a.url + "/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        res = json.load(r)
    probs = res.get("completion_probabilities", [])
    out = {
        "backend": "llama.cpp",
        "prompt": prompt,
        "tokens": [p["id"] for p in probs],
        "text": res.get("content", ""),
        "top": [[[t["id"], t["logprob"]] for t in p["top_logprobs"]] for p in probs],
        "timings": res.get("timings", {}),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(out["text"])


if __name__ == "__main__":
    main()
