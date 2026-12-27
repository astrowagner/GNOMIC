#!/usr/bin/env python3
"""Check that a second reduction of a dataset is refused while the first is at work, and not after it.

Usage
-----
    python3 check_one_run.py

Prints ``ALL OK``; an assertion fails otherwise.
"""
import os
import subprocess
import sys
import tempfile

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, CODE)
HOLD = "import sys; sys.path.insert(0, sys.argv[1]); from gnomic_reduce.pipeline import one_run; " \
       "h = one_run(sys.argv[2]); print('held', flush=True); sys.stdin.read()"


def main() -> None:
    """Run the check."""
    from gnomic_reduce.pipeline import one_run
    with tempfile.TemporaryDirectory() as out:
        p = subprocess.Popen([sys.executable, "-c", HOLD, CODE, out], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "held"
        try:
            one_run(out)
        except FileExistsError as exc:
            assert f"process {p.pid}" in str(exc), exc
        else:
            raise AssertionError("two runs at once")
        p.kill()                                    # a run that dies does not leave the folder locked
        p.wait()
        one_run(out).close()
        one_run(out).close()
    print("ALL OK")


if __name__ == "__main__":
    main()
