#!/usr/bin/env python3
"""Set two greedy runs side by side (each the JSON of `inkling --json` or llama_ref.py).

    python -I compare.py A.json B.json

Reports the first position where the greedy tokens differ and, over the shared prefix, how the top-1
log-probabilities and the top-k sets agree. Positions after a divergence condition on different text, so
only the shared prefix is compared.
"""
import json
import sys


def main():
    a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    assert a["prompt"] == b["prompt"], "the two runs have different prompts"
    ta, tb = a["tokens"], b["tokens"]
    n = min(len(ta), len(tb))
    first = next((i for i in range(n) if ta[i] != tb[i]), None)
    shared = n if first is None else first + 1   # the diverging position's distribution is still comparable
    max_dlp, sum_dlp, overlap = 0.0, 0.0, 0
    for i in range(shared):
        da = dict((t, lp) for t, lp in a["top"][i])
        db = dict((t, lp) for t, lp in b["top"][i])
        common = set(da) & set(db)
        overlap += len(common)
        for t in common:
            d = abs(da[t] - db[t])
            max_dlp = max(max_dlp, d)
            sum_dlp += d
    k = len(a["top"][0]) if a["top"] else 0
    print(f"{a['backend']} vs {b['backend']}: {n} positions, "
          + ("greedy tokens identical" if first is None else f"first difference at position {first}"))
    if first is not None:
        i = first
        print(f"  at {i}: {a['backend']} {a['top'][i][:3]}  {b['backend']} {b['top'][i][:3]}")
    if shared:
        print(f"  top-{k} overlap {overlap / (shared * k):.3f}; |d logprob| on shared tokens: "
              f"max {max_dlp:.4f}, mean {sum_dlp / max(overlap, 1):.4f}")
    sys.exit(0 if first is None else 1)


if __name__ == "__main__":
    main()
