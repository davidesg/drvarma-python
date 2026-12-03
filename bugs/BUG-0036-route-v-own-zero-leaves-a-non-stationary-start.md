---
id: BUG-0036
title: On route V, an own zero can leave the own part's start non-stationary, and the ladder fails at the diagonal system
status: fixed
severity: medium
component: ladder
found_in: 0.4.0
fixed_in: unreleased
reported: 2026-12-03
reporter: Claude — the gas furnace example of atsw-gui (video «SIM 2»)
tags: [route-v, zeros, start, homologation]
references:
  - bugs/BUG-0036-repro/repro.py
  - src/drvarma/ladder.py (LadderSeries.with_regular, Ladder._substitute)
  - atsw-gui engines/drvarma BUG-0011 (escalera.c, v_sustituye), the same defect in the C
---

## Summary

On route V the own part starts at the univariate's regular polynomials, and
the own zeros (`own_zeros`, the C's `-zero "phi_A[B^k]"`) were applied to
that start. What was left could be non-stationary: the gas furnace's CO2, an
AR(5) in levels, without its B^5 gives 1 − 2.117 + 1.325 + 0.125 − 0.400 =
−0.066 at B = 1. The diagonal system could not be evaluated there and the
ladder raised `the diagonal system failed (ifault 3)`. The C did the same
(its BUG-0011).

## Fix

As the C: when, with its zeros, the own AR that starts from the univariate
is not stationary (the MA not invertible), that part starts at zero, as when
the univariate does not fit in p, and `route_notes` says so in the C's words.
Only when an own zero was given: without zeros nothing changes.

**Validation.** The repro exits 0 with logL −2638.928626, the C's;
`tests/test_bug_0036_route_v_own_zero.py` checks it, the nine zeros of the
VAR(6) simplification (−2641.868329) and the VAR(6) without zeros
(−2638.762693), all against the C's battery (section 10i'').
