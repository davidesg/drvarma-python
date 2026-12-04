"""BUG-0036: on route V an own zero can leave the own start non-stationary.

The gas furnace (atsw-gui's tiao_box example): GAS.pre (an AR(3)) and CO2.pre
(an AR(5)), VAR(6) by route V with the CO2's B^5 at zero. The ladder raised
"the diagonal system failed (ifault 3)"; the C (its BUG-0011) estimates
logL -2638.928626.

Exits 1 while the port does not estimate it, 0 when it does.

    python3 bugs/BUG-0036-repro/repro.py   # exits 1 while open
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from drvarma.ladder import Ladder, LadderError  # noqa: E402

L = Ladder([os.path.join(HERE, "GAS.pre"), os.path.join(HERE, "CO2.pre")], 6, 0, False,
           route="v", own_zeros={"CO2": {"ar": [5]}})
try:
    r = L.fit()
except LadderError as e:
    print("OPEN:", e)
    sys.exit(1)
print(f"fixed: logL {r.logL:.6f} (the C: -2638.928626)")
sys.exit(0 if abs(r.logL + 2638.928626) < 1e-4 else 1)
