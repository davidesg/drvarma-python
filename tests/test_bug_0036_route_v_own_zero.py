"""BUG-0036 (the C's BUG-0011): on route V, an own zero that leaves the own
start non-stationary makes that part start at zero. The numbers are the C's
battery's (engines/drvarma/tests/escalera, section 10i'')."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from drvarma.ladder import Ladder  # noqa: E402

D = os.path.join(os.path.dirname(__file__), "..", "bugs", "BUG-0036-repro")
F = [os.path.join(D, "GAS.pre"), os.path.join(D, "CO2.pre")]


def test_the_own_zero_starts_at_zero_and_estimates():
    L = Ladder(F, 6, 0, False, route="v", own_zeros={"CO2": {"ar": [5]}})
    assert L.fit().logL == pytest.approx(-2638.928626, abs=1e-4)
    assert L.route_notes == ["with its zeros, CO2's univariate AR is not stationary: "
                             "its own AR starts at zero."]


def test_the_simplification_of_the_var6():
    zeros = ["AR1[CO2<-GAS]", "AR2[CO2<-GAS]", "AR3[GAS<-CO2]", "AR4[GAS<-CO2]", "AR4[CO2<-GAS]",
             "AR5[GAS<-CO2]", "AR5[CO2<-GAS]", "AR6[GAS<-CO2]"]
    L = Ladder(F, 6, 0, False, route="v", zeros=zeros, own_zeros={"CO2": {"ar": [5]}})
    assert L.fit().logL == pytest.approx(-2641.868329, abs=1e-4)


def test_without_own_zeros_nothing_changes():
    L = Ladder(F, 6, 0, False, route="v")
    assert L.fit().logL == pytest.approx(-2638.762693, abs=1e-4)
    assert not any("starts at zero" in n for n in L.route_notes)
