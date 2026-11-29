"""-O g: the origin of the forecast report, independent of the estimation
window, as in the C (atsw-gui #231) and in drtran. The parameters and sigma2
stay the estimation's."""
import os
import re

import pytest

from drvarma.ladder import Ladder, LadderError, main

D = os.path.join(os.path.dirname(__file__), "data", "ladder")
EXT = [os.path.join(D, f"IPC_{c}_ext.pre") for c in ("ES", "FR", "DE")]
REF = os.path.join(D, "origin")


def _table(path):
    out, cur = {}, None
    for line in open(path):
        m = re.match(r"\s*Series (?:\d+ \()?(\w+)", line)
        if m:
            cur = m.group(1)
            continue
        t = line.split()
        if cur and len(t) >= 8 and re.match(r"\d+/\d{4}$", t[0]):
            out[(cur, t[0])] = [float(x) for x in t[1:8]]
    return out


@pytest.fixture(scope="module")
def var1():
    L = Ladder(EXT, 1, 0, estwin=216)
    L.fit()
    return L


@pytest.mark.parametrize("flag, ref", [("-1", "var1_estwin216_O-1.forecast"),
                                       ("240", "var1_estwin216_O240.forecast")])
def test_the_report_from_another_origin_is_the_cs(tmp_path, flag, ref):
    """Level, band, period and annual variation with their s.d.: the C's file."""
    name = str(tmp_path / "X")
    assert main(EXT + ["1", "0", "-forecast", "6", "-estwin", "216", "-O", flag,
                       "-o", name]) == 0
    ours, c = _table(name + ".forecast"), _table(os.path.join(REF, ref))
    assert len(c) == 18 and set(ours) == set(c)
    assert max(abs(a - b) for k in c for a, b in zip(ours[k], c[k])) < 1.5e-4


def test_the_origin_is_the_last_row_of_the_recursive_evaluation(var1):
    """The fixed-parameter forecast from the last datum was already there, in
    recursive(): the report now leaves from it."""
    rows, _ = var1.recursive(6)
    last = max(o for o, *_ in rows)
    ref = {(s, h): v for o, s, h, v, _a in rows if o == last}
    fc = var1.forecast(6, origin=-1)
    assert fc[0]["origin"] == last == (2023, 11)
    for f in fc:
        for h in range(1, 7):
            assert f["level"][h - 1] == pytest.approx(ref[(f["series"], h)], rel=1e-12)


def test_the_origin_does_not_move_the_estimation_sample(var1):
    before = [s.nobs for s in var1.series]
    a = var1.forecast(3)
    var1.forecast(3, origin=-1)
    var1.forecast(3, origin=240)
    assert [s.nobs for s in var1.series] == before
    assert var1.forecast(3)[0]["level"][0] == a[0]["level"][0]
    # the window end named as an origin is the default
    assert var1.forecast(3, origin=216)[0]["level"][0] == a[0]["level"][0]


def test_the_scale_is_the_estimations(var1):
    """One-step s.d.: the same from the window end and from the last datum."""
    a, b = var1.forecast(1), var1.forecast(1, origin=-1)
    assert a[0]["sd"][0] == pytest.approx(b[0]["sd"][0], rel=1e-12)
    assert a[0]["level"][0] != b[0]["level"][0]


def test_refusals_are_the_cs(var1, capsys):
    with pytest.raises(LadderError, match="beyond the 263 observations of IPC_ES"):
        var1.forecast(3, origin=100000)
    with pytest.raises(LadderError, match="needs an observation number"):
        var1.forecast(3, origin=0)
    with pytest.raises(SystemExit, match="-O needs a horizon"):
        main(EXT[:2] + ["0", "0", "-O", "-1"])
    with pytest.raises(SystemExit, match="needs an observation number"):
        main(EXT[:2] + ["0", "0", "-forecast", "3", "-O", "0"])
