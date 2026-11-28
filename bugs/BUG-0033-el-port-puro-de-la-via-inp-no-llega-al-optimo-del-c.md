---
id: BUG-0033
title: The pure-Python .inp path is not the C's — on PSW VARMA(1,1) it stops 0.22 below the C's optimum, and on the boundary its BFGS standard errors are another path's
status: wontfix
severity: medium
component: engine
found_in: 0.3.4
fixed_in:
reported: 2026-11-28
reporter: David / Claude — the resync of csrc with the C (BUG-0002)
tags: [inp-path, estimate_py, homologation, pure-python]
references:
  - bugs/BUG-0033-repro/repro.py
  - tests/test_inp_path_as_the_c.py (the four cases marked xfail)
  - tests/data/inp_c/cases.json (the C's numbers)
  - src/drvarma/estimate_py.py
  - BUG-0002
---

## Summary

The deprecated `.inp` path (`estimate_w`, `Model`) was homologated against
the frozen 0.4.1 program, not the current C. With `csrc/` resynced to the C
of record (BUG-0002), the port with the compiled engine gives the C's
parameter table line for line on six cases of the C's battery. The
pure-Python estimator (`estimate_py`) does not, on four of them:

| case | ΔlogL (pure − C) | what |
|---|---|---|
| c1 IPC AR(1) | 0 | fdhess SEs to 1.6e-4: fine |
| c2 IPC ARMA(2,1) diag Σ | −0.00005 | on the boundary: BFGS SEs up to 2× |
| c3 PSW ARMA(1,1) | **−0.218** | stops elsewhere |
| c5 EU diag AR/MA | 0 | same logL, estimates 1e-2 apart (a flat direction?) |
| c6 IPC AR(1), method 2 | 0 | fine |
| c7 IPC ARMA(1,1) twostep | +0.0016 | the C stops lower |

## Impact

Medium. Only the deprecated `.inp` path and only without the compiled engine
(no binary wheel: free-threaded builds, 32-bit Windows, DRVARMA_NO_ENGINE).
The ladder, what sima uses, is homologated separately and is not affected.

## Reproduction

`bugs/BUG-0033-repro/repro.py`: PSW VARMA(1,1) with DRVARMA_NO_ENGINE=1
gives logL −871.542051; the C, −871.32401308. Exits 1 while open.

## Root cause (2026-11-28)

There is none in the port's algorithm. Followed iteration by iteration
(`estimate_w(maxits=k)` against `estimate_w_py(maxits=k)`, k = 1…500):

- **c2, c3, c7: the MA wall.** On PSW ARMA(1,1) the two paths agree to
  1e-9 in every parameter up to iteration 30 and to 3e-6 at 60. From there
  they part (5.6e-2 at 70) while both climb to the invertibility wall, and
  both stop ON it, with an MA root of modulus 1.00005 and termcode 3: the C at
  −871.324013 after 100 iterations, Python at −871.542051 after 109. c2 and
  c7 end on the wall too (maximum MA modulus 1.00005, the C's
  `ma_boundary` = 2). With no interior maximum the stopping point is a
  property of the path, not of the model, and two arithmetics that agree to
  rounding part there. This is the property `docs/HOMOLOGATION.md` already
  states for the ladder (BUG-0030): on the wall, the compiled likelihood only.
- **c5: not a difference.** The model is the C's to 1e-8 (μ, Φ, Σ). Only
  the unnormalised Q differs, by about 1 %: Q → cQ is a flat direction of the
  concentrated likelihood, and the table prints Q on the scale the path ended
  at (the C's `cov[1,1]` is 1.220120, "normalised" only in the sense that
  fdhess holds it).

## Fix

None to the estimator: the pure-Python path is the C's wherever there is an
interior maximum. The test says so instead of marking a defect:

- c5 is compared with the C's table relative to `cov[1,1]`, and passes;
- c2, c3 and c7 are skipped without the compiled engine, with the reason,
  as the ladder's wall cases; with it they are the C's line for line.

## Validation

`tests/test_inp_path_as_the_c.py`: with the engine 6 of 6; pure Python 3 of
3 off the wall, c5 included. The repro keeps exiting 1: it shows the
property (two points on the wall), not a defect.
