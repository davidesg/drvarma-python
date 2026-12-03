"""The re-homologation with the C of December 2026, fifth part: the
identification by matrices (the C's -matrices, atsw-gui #243), which is this
port's identification_mv on the gate's stationary series. The numbers are
the C's: engines/drvarma/tests/escalera, section 10i'. The C prints them to
four decimals (six for diag Sigma); the port gives them to every printed
digit.

When ATSW_GUI names a built checkout of atsw-gui, the C is also run and its
block read, number by number (docs/HOMOLOGATION.md)."""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from drvarma.identification_mv import (corr_matrices, determinants,  # noqa: E402
                                       partial_corr_matrices, q_partial_corr_matrices,
                                       stepwise_ar)
from drvarma.ladder import Ladder  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "data", "ladder")


def F(*names):
    return [os.path.join(D, n + ".pre") for n in names]


def gate_w(files):
    """The stationary series of the diagonal system: what the C's -matrices
    (and -echelon search) work on."""
    L = Ladder(files, 0, 0, True)
    L.fit()
    return np.asarray(L.cast(L.result.x)[4], float)


MM = F("MUSKRAT_m03", "MINK_m02")
III = F("IPI_m07", "IPC_m07", "WTI_m03")


def test_muskrat_and_mink():
    """6 lags (max(6, 1)), 61 observations: the C's section 10i'."""
    W = gate_w(MM)
    assert W.shape == (61, 2)
    R, se = corr_matrices(W, 6)
    assert np.round(R[0], 4).tolist() == [[0.2231, -0.643], [0.0293, 0.6508]]
    S, _ = partial_corr_matrices(W, 6)
    assert np.round(S[1, 0], 4).tolist() == [-0.207, 0.3223]
    Sq, _ = q_partial_corr_matrices(W, 6, 1)
    assert np.round(Sq[1, 0], 4).tolist() == [0.2295, 1.2728]
    sw = stepwise_ar(W, 6)
    assert round(sw["M"][0], 4) == 66.5861 and round(sw["aic"][0], 4) == 716.6634
    assert round(sw["sigma"][0][0], 6) == 762.070047
    assert round(sw["M"][1], 4) == 8.662 and round(sw["pvalue"][1], 4) == 0.0701
    assert np.round(sw["T"][0][0], 2).tolist() == [0.06, -6.2]


def test_three_monthly_series_with_a_row_factor():
    """12 lags (the frequency), 215 observations; the determinants."""
    W = gate_w(III)
    assert W.shape == (215, 3)
    sw = stepwise_ar(W, 12)
    assert round(sw["M"][2], 4) == 18.112 and round(sw["pvalue"][2], 4) == 0.0339
    R, _ = corr_matrices(W, 12)
    S, _ = partial_corr_matrices(W, 12)
    assert f"{determinants(R)[0]:.4g}" == "-0.008837"
    assert f"{determinants(S)[0]:.4g}" == "-0.01038"


def _atsw_gui():
    d = os.environ.get("ATSW_GUI")
    return os.path.abspath(d) if d and os.path.isdir(os.path.join(d, "engines", "drvarma")) else None


def _c_bin():
    b = os.environ.get("DRVARMA_C_BIN")
    if not b and _atsw_gui():
        b = os.path.join(_atsw_gui(), "engines", "drvarma", "bin",
                         "drvarma.exe" if sys.platform == "win32" else "drvarma")
    return b if b and os.path.exists(b) else None


def test_the_c_block_is_the_port():
    """Every printed number of the C's block against the port's."""
    c = _c_bin()
    if not c:
        pytest.skip("no C binary: set ATSW_GUI (docs/HOMOLOGATION.md)")
    W = gate_w(MM)
    with tempfile.TemporaryDirectory() as t:
        subprocess.run([c, *MM, "0", "0", "-matrices", "-o", "o"], cwd=t, capture_output=True,
                       text=True, timeout=600)
        txt = open(os.path.join(t, "o.out"), errors="replace").read()
    K, m = 6, 2
    R, _ = corr_matrices(W, K)
    S, _ = partial_corr_matrices(W, K)
    Sq = [q_partial_corr_matrices(W, K, q)[0] for q in (1, 2)]
    sw = stepwise_ar(W, K)
    names = ["MUSKRAT", "MINK"]
    for tag, M in [("R", R), ("S", S), ("S(1)", Sq[0]), ("S(2)", Sq[1]), ("P", sw["P"])]:
        for k in range(K):
            for i in range(m):
                row = re.search(rf"^  {re.escape(tag)}\s+{k + 1}\s+{names[i]}\s+(\S+)\s+(\S+)", txt, re.M)
                assert row, (tag, k, i)
                got = [float(x) for x in row.groups()]
                assert got == pytest.approx(np.asarray(M[k][i], float), abs=6e-5), (tag, k, i)
    for l in range(K):
        row = re.search(rf"^  M\s+{l + 1}\s+(\S+)\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", txt, re.M)
        Ml, pv, aic, s1, s2 = (float(x) for x in row.groups())
        assert Ml == pytest.approx(sw["M"][l], abs=6e-5)
        assert pv == pytest.approx(sw["pvalue"][l], abs=6e-5)
        assert aic == pytest.approx(sw["aic"][l], abs=6e-5)
        assert [s1, s2] == pytest.approx(sw["sigma"][l], abs=6e-7)
