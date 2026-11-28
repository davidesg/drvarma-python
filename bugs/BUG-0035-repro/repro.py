"""BUG-0035: the port's .inp CLI fails with -diagar -diagcov at p > 1.

IPC3 (three CPIs), `3 0 -mean -diagar -diagcov` (the C battery's case
g1_ipc3_diag without -deseason). The C writes its .out; the port's CLI dies
in report._wald (IndexError: index 17 is out of bounds for axis 0 with size
15): the Wald blocks index the full AR matrices, and with -diagar only their
diagonals are parameters. No .out is written.

Exits 1 while the port writes no .out.

    python3 bugs/BUG-0035-repro/repro.py   # exits 1 while open
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "src")

with tempfile.TemporaryDirectory() as t:
    shutil.copy(os.path.join(HERE, "IPC3.inp"), t)
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "drvarma.cli", "IPC3", "3", "0", "-mean",
                        "-diagar", "-diagcov"], cwd=t, env=env,
                       capture_output=True, text=True, timeout=1800)
    ok = os.path.exists(os.path.join(t, "IPC3.out"))
print((r.stderr or "").strip().splitlines()[-1:] or "")
if not ok:
    print("OPEN: no .out with -diagar -diagcov")
    sys.exit(1)
print("closed")
sys.exit(0)
