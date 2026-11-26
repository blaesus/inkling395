#!/usr/bin/env python3
"""Write a long test text from a public source that every box has: a CPython standard-library module.

    python -I make_text.py json.decoder 9000 OUT.txt      first 9000 characters of json/decoder.py
"""
import importlib
import pathlib
import sys


def main():
    mod, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    src = pathlib.Path(importlib.import_module(mod).__file__).read_text(encoding="utf-8")
    pathlib.Path(out).write_text(src[:n], encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
