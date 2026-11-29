"""fuf's FORECAST REPORT in the ladder's .out: the table the C writes after
its own forecast block (escalera.c, write_fuf_report), the same in fue,
drtran, drvec and here. Its ERR column is where the one-step errors of the
observations that arrive after the window are read (tracking)."""
import os

import pytest

from drvarma.ladder import main

D = os.path.join(os.path.dirname(__file__), "data", "ladder")
EXT = [os.path.join(D, f"IPC_{c}_ext.pre") for c in ("ES", "FR", "DE")]
ANN = [os.path.join(D, "MUSKRAT_m03.pre"), os.path.join(D, "MINK_m02.pre")]
CASES = {"end": EXT + "1 0 -forecast 6 -estwin 216 -O -1".split(),
         "g240": EXT + "1 0 -forecast 6 -estwin 216 -O 240".split(),
         "ann": ANN + "1 0 -forecast 4".split()}


def _blocks(text):
    out, on = [], False
    for line in text.splitlines():
        if line.startswith("FORECAST REPORT: "):
            on = True
        if "RECURSIVE FORECAST EVALUATION" in line:
            on = False
        line = line.rstrip()
        if on and line.strip("=") != "":
            out.append(line)
    return out


@pytest.mark.parametrize("label", sorted(CASES))
def test_the_table_is_the_cs(tmp_path, label):
    name = str(tmp_path / "X")
    assert main(CASES[label] + ["-o", name]) == 0
    mine = _blocks(open(name + ".out").read())
    theirs = open(os.path.join(D, "fuf_report", label + ".txt")).read().splitlines()
    assert len(mine) == len(theirs)
    for a, b in zip(mine, theirs):
        if a == b:
            continue
        # off the C's platform the last digit of a number may move
        ta, tb = a.split(), b.split()
        assert len(ta) == len(tb), (a, b)
        for x, y in zip(ta, tb):
            if x != y:
                assert float(x) == pytest.approx(float(y), abs=2e-4), (a, b)


def test_the_err_column_carries_the_new_observations(tmp_path):
    """With the window at 216 and the origin at the last datum, the rows of
    the last observations carry their one-step error with the window's
    parameters: none of them is a dash."""
    name = str(tmp_path / "X")
    assert main(CASES["end"] + ["-o", name]) == 0
    b = _blocks(open(name + ".out").read())
    i = b.index("VARIABLE NAME: IPC_ES")
    assert b[i + 1] == "FORECAST ORIGIN : 11/2023"
    obs = [l for l in b[i:i + 20] if l.strip().startswith(("5/2023", "11/2023"))]
    assert len(obs) == 2 and all(l.split()[-1] != "-" for l in obs)
    fc = [l for l in b[i:i + 20] if l.strip().startswith("12/2023")]
    assert fc and fc[0].split()[-1] == "-"


def test_the_forecast_file_does_not_carry_it(tmp_path):
    """As in the C: the table goes to the .out only."""
    name = str(tmp_path / "X")
    assert main(CASES["ann"] + ["-o", name]) == 0
    assert "FORECAST REPORT" not in open(name + ".forecast").read()
