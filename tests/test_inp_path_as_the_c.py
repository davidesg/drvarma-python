"""The deprecated .inp path against the C of record (BUG-0002).

``tests/data/inp_c/cases.json`` holds, for six cases of the C's battery
(atsw-gui ``engines/drvarma/tests/banco``, whose references are byte goldens),
the C's log-likelihood, how it got the standard errors and its parameter
table. The vendored C (``csrc/``) is the C's, so with the compiled engine the
port's table is the C's line for line. The pure-Python estimator is held to
the C's numbers where there is an interior maximum. Where the search ends on
the MA wall (c2, c3, c7) there is none: the point it stops at is the path's,
and the pure-Python arithmetic parts from the C's there, as on the ladder
(docs/HOMOLOGATION.md, BUG-0030); those cases are checked with the compiled
likelihood only (BUG-0033)."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import drvarma

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "inp_c")
REC = json.load(open(os.path.join(D, "cases.json"), encoding="utf-8"))
SRC = os.path.join(HERE, "..", "src")


def _run(case, tmp_path, no_engine):
    shutil.copy(os.path.join(D, case["file"]), tmp_path)
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if no_engine:
        env["DRVARMA_NO_ENGINE"] = "1"
    else:
        env.pop("DRVARMA_NO_ENGINE", None)
    base = case["file"][:-4]
    subprocess.run([sys.executable, "-m", "drvarma.cli", base, *case["c_args"].split()],
                   cwd=tmp_path, env=env, capture_output=True, text=True, timeout=1800)
    t = open(os.path.join(tmp_path, base + ".out"), errors="replace").read()
    logl = float(re.findall(r"Log-likelihood = (-?[\d.]+)", t)[-1])
    se = re.search(r"^Standard errors: (.*)$", t, re.M).group(1).strip()
    rows = []
    for line in t[t.index("Std.Error   t-stat"):].splitlines()[2:]:
        if not line.strip() or line.startswith("---") or line.startswith("Standard errors"):
            break
        rows.append(line.rstrip())
    return logl, se, rows


def _numbers(rows):
    out = {}
    for line in rows:
        x = line.split()
        try:
            out[x[0]] = (float(x[1]), float(x[2]))
        except (ValueError, IndexError):
            if len(x) > 2 and x[2] == "(normalised)":   # cov[1,1], held
                out[x[0]] = (float(x[1]), None)
    return out


@pytest.mark.skipif(drvarma.engine_backend() != "c", reason="needs the compiled engine")
@pytest.mark.parametrize("case", REC["cases"], ids=[c["name"] for c in REC["cases"]])
def test_with_the_engine_the_table_is_the_cs(case, tmp_path):
    logl, se, rows = _run(case, tmp_path, no_engine=False)
    assert logl == pytest.approx(case["logL"], abs=1e-5)
    assert se == case["se_method"]
    assert rows == case["table"]


# On the MA wall (BUG-0033): no interior maximum, so the point where the search
# stops is the path's. The pure-Python path is the C's to ~1e-9 for dozens of
# iterations and parts from it there by rounding (PSW ARMA(1,1): at iteration
# ~60; both end with an MA root of modulus 1.00005, termcode 3). Checked with
# the compiled likelihood only, as the ladder's wall cases.
ON_THE_WALL = {"c2_ipc_arma21", "c3_psw_arma11", "c7_ipc_twostep"}


@pytest.mark.parametrize("case", REC["cases"], ids=[c["name"] for c in REC["cases"]])
def test_the_pure_python_estimator_gives_the_cs_numbers(case, tmp_path):
    if case["name"] in ON_THE_WALL:
        pytest.skip("on the MA wall: the stopping point is the path's; checked "
                    "with the compiled likelihood only (BUG-0033)")
    logl, se, rows = _run(case, tmp_path, no_engine=True)
    assert logl == pytest.approx(case["logL"], abs=1e-5)
    assert se == case["se_method"]
    got, want = _numbers(rows), _numbers(case["table"])
    assert got.keys() == want.keys()
    # Q is estimated unnormalised and Q -> cQ is a flat direction of the
    # concentrated likelihood: the table's cov[i,j] are on an arbitrary scale,
    # the one the path ended at (c5: the same model, Q 1 % apart). Compare
    # them, and their standard errors, relative to cov[1,1].
    gs = got.get("cov[1,1]", (1.0, None))[0]
    ws = want.get("cov[1,1]", (1.0, None))[0]
    for k in want:
        g, w = got[k], want[k]
        if k.startswith("cov["):
            g = (g[0] / gs, None if g[1] is None else g[1] / gs)
            w = (w[0] / ws, None if w[1] is None else w[1] / ws)
        assert g[0] == pytest.approx(w[0], abs=2e-6), k
        if w[1] is None:                      # the held cov[1,1]
            assert g[1] is None, k
            continue
        # fdhess by finite differences in Python and in C: the last digits
        assert g[1] == pytest.approx(w[1], rel=5e-4), k
