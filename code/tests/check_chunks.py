#!/usr/bin/env python3
"""Check that every coadd goes into exactly one chunk, whatever the length of the last one.

Usage
-----
    python3 check_chunks.py

Prints ``ALL OK``; an assertion fails otherwise.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main() -> None:
    """Run the check."""
    from gnomic_reduce.products import split_chunks
    for n in range(0, 1500):
        for k in (1, 7, 200):
            use = list(range(5, 5 + 3 * n, 3))
            ch = split_chunks(use, k)
            assert [i for c in ch for i in c] == use, (n, k)
            assert len(ch) < 2 or len(ch[-1]) >= k // 4, (n, k)
    assert [len(c) for c in split_chunks(range(1238), 200)] == [200] * 5 + [238]
    print("ALL OK")


if __name__ == "__main__":
    main()
