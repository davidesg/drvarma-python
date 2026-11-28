"""`-deseason` against the C of record (BUG-0003, the C's BUG-0010).

Both engines now do Box-Cox -> d=1 -> deseasonalization: the pattern is
estimated on the differences of the Box-Cox series, subtracted there, and the
forecasts are re-seasonalized there. ``tests/data/inp_c/deseason/cases.json``
holds, for the 11 ``-deseason`` cases of the C's battery (atsw-gui
``engines/drvarma/tests/banco``), the C's log-likelihood, iterations,
estimates, forecast table and recursive forecasts.

With the compiled engine the port gives the same log-likelihood, the same
iterations, the same estimates and the same forecast, line for line; the
recursive forecasts (``-estwin``) to their sixth decimal, give or take one in
the last digit, the rounding of the harmonic regression below. The
standard errors are not compared: the fdhess at these optima moves by up to
2.5 % with a perturbation of the data of 1e-13, which is the size of the
difference between GSL's and numpy's least squares in the harmonic
regression (measured on pt_de_p1, 2026-11-28).

The ``-estwin`` cases need BUG-0034's fix (the fit on the window) and the
``-diagar -diagcov`` ones BUG-0035's (the Wald blocks)."""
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
    nit = int(re.search(r"(?:CONVERGED|STOPPED) after (\d+) iterations", out).group(1))
    est = []
    for line in out[out.index("Std.Error   t-stat"):].splitlines()[2:]:
        if not line.strip() or line.startswith("---") or line.startswith("Standard errors"):
            break
        x = line.split()
        try:
            est.append([x[0], float(x[1])])
        except (ValueError, IndexError):
            pass
    fc = rec = None
    path = os.path.join(tmp_path, base + ".forecast")
    if os.path.exists(path):
        fc = [l.rstrip() for l in open(path) if re.match(r"\s*\d+/\d{4}\s", l)]
    path = os.path.join(tmp_path, base + ".recursive")
    if os.path.exists(path):
        rec = [l.rstrip() for l in open(path) if re.match(r"\d+/\d{4} ", l)]
    return logl, nit, est, fc, rec


@pytest.mark.skipif(drvarma.engine_backend() != "c", reason="needs the compiled engine")
@pytest.mark.parametrize("case", REC["cases"], ids=[c["name"] for c in REC["cases"]])
def test_deseason_with_the_engine_is_the_cs(case, tmp_path):
    logl, nit, est, fc, rec = _run(case, tmp_path)
    assert logl == pytest.approx(case["logL"], abs=1e-5)
    assert nit == case["nit"]
    # the port lists the fixed cov[1,1] too (a presentation difference,
    # STATUS.md); every coefficient of the C's table is the port's
    port = dict(est)
    assert {n: port.get(n) for n, _, _ in case["estimates"]} == \
        {n: v for n, v, _ in case["estimates"]}
    assert fc == case["forecast"]
    if case["recursive"] is None:
        assert rec is None
    else:
        assert [r.rsplit(" ", 1)[0] for r in rec] == \
            [r.rsplit(" ", 1)[0] for r in case["recursive"]]
        got = [float(r.rsplit(" ", 1)[1]) for r in rec]
        want = [float(r.rsplit(" ", 1)[1]) for r in case["recursive"]]
        assert got == pytest.approx(want, abs=1.5e-6)
