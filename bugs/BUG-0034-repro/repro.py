"""BUG-0034: with -estwin the port's .out is the full-sample fit; the C's is
the estimation window's.

WTI_IPC_ES_ext (263 months, 2002-2023), `1 0 -mean -forecast 24 -estwin 216`
(the C battery's case c4_wti_es_estwin without -deseason). The C (atsw-gui
engines/drvarma at d603ea1) estimates on the window, 215 effective
observations, logL -929.72669923, and so do its .forecast and .recursive. The
port's CLI fits the whole sample for the .out and the .forecast (262
observations, logL -1211.144352); only its .recursive uses the window.

Exits 1 while the port's .out logL is more than 1e-5 from the C's.

    python3 bugs/BUG-0034-repro/repro.py   # exits 1 while open
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "src")
C_LOGL = -929.72669923

with tempfile.TemporaryDirectory() as t:
    shutil.copy(os.path.join(HERE, "WTI_IPC_ES_ext.inp"), t)
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, "-m", "drvarma.cli", "WTI_IPC_ES_ext", "1", "0",
                    "-mean", "-forecast", "24", "-estwin", "216"], cwd=t, env=env,
                   capture_output=True, text=True, timeout=1800)
    out = open(os.path.join(t, "WTI_IPC_ES_ext.out"), errors="replace").read()
logl = float(re.findall(r"Log-likelihood = (-?[\d.]+)", out)[-1])
nobs = re.search(r"(\d+) observations: from", out).group(1)
print(f"port .out: logL {logl:.6f} on {nobs} observations; the C's: {C_LOGL:.6f} on 215")
if abs(logl - C_LOGL) > 1e-5:
    print("OPEN: with -estwin the port's .out is the full-sample fit")
    sys.exit(1)
print("closed")
sys.exit(0)
