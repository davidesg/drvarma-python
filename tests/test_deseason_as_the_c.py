"""`-deseason` against the C of record (BUG-0003, the C's BUG-0010).

Both engines now do Box-Cox -> d=1 -> deseasonalization: the pattern is
estimated on the differences of the Box-Cox series, subtracted there, and the
forecasts are re-seasonalized there. ``tests/data/inp_c/deseason/cases.json``
holds, for the full-sample ``-deseason`` cases of the C's battery (atsw-gui
``engines/drvarma/tests/banco``), the C's log-likelihood, iterations,
estimates and forecast table.

With the compiled engine the port gives the same log-likelihood, the same
iterations, the same estimates and the same forecast, line for line. The
standard errors are not compared: the fdhess at these optima moves by up to
2.5 % with a perturbation of the data of 1e-13, which is the size of the
difference between GSL's and numpy's least squares in the harmonic
regression (measured on pt_de_p1, 2026-11-28).

The battery's cases with ``-estwin`` or ``-diagar -diagcov`` are left out:
the port's ``.inp`` CLI differs from the C's there with or without
``-deseason`` (BUG-0034, BUG-0035)."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import drvarma

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "inp_c", "deseason")
REC = json.load(open(os.path.join(D, "cases.json"), encoding="utf-8"))
SRC = os.path.join(HERE, "..", "src")


def _run(case, tmp_path):
    shutil.copy(os.path.join(D, case["file"]), tmp_path)
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop("DRVARMA_NO_ENGINE", None)
    base = case["file"][:-4]
    subprocess.run([sys.executable, "-m", "drvarma.cli", base, *case["c_args"].split()],
                   cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1800)
    out = open(os.path.join(tmp_path, base + ".out"), errors="replace").read()
    logl = float(re.findall(r"Log-likelihood = (-?[\d.]+)", out)[-1])
    nit = int(re.search(r"CONVERGED after (\d+) iterations", out).group(1))
    est = []
    for line in out[out.index("Std.Error   t-stat"):].splitlines()[2:]:
        if not line.strip() or line.startswith("---") or line.startswith("Standard errors"):
            break
        x = line.split()
        try:
            est.append([x[0], float(x[1])])
        except (ValueError, IndexError):
            pass
    fc = None
    path = os.path.join(tmp_path, base + ".forecast")
    if os.path.exists(path):
        fc = [l.rstrip() for l in open(path) if re.match(r"\s*\d+/\d{4}\s", l)]
    return logl, nit, est, fc


@pytest.mark.skipif(drvarma.engine_backend() != "c", reason="needs the compiled engine")
@pytest.mark.parametrize("case", REC["cases"], ids=[c["name"] for c in REC["cases"]])
def test_deseason_with_the_engine_is_the_cs(case, tmp_path):
    logl, nit, est, fc = _run(case, tmp_path)
    assert logl == pytest.approx(case["logL"], abs=1e-5)
    assert nit == case["nit"]
    # the port lists the fixed cov[1,1] too (a presentation difference,
    # STATUS.md); every coefficient of the C's table is the port's
    port = dict(est)
    assert {n: port.get(n) for n, _, _ in case["estimates"]} == \
        {n: v for n, v, _ in case["estimates"]}
    assert fc == case["forecast"]
