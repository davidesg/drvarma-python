---
id: BUG-0034
title: With -estwin the port's .out and .forecast are the full-sample fit; the C's are the estimation window's
status: fixed
severity: medium
component: cli
found_in: 0.3.4
fixed_in: unreleased (after 0.3.4)
reported: 2026-11-28
reporter: Claude — homologating -deseason with the C (BUG-0003)
tags: [inp-path, estwin, homologation]
references:
  - bugs/BUG-0034-repro/repro.py
  - src/drvarma/cli.py (the -estwin branch)
  - atsw-gui engines/drvarma tests/banco (c4_wti_es_estwin, g1_ipc3_ext_diag, pt_de_ext_diag)
---

## Summary

With `-estwin N` the C (atsw-gui `engines/drvarma`) estimates the model on the
first N raw observations and writes that fit in the `.out`, forecasts from it
and writes the fixed-parameter recursive forecasts. The port's CLI fits the
whole sample for the `.out` and the `.forecast`; only its `.recursive` uses
the window.

## Impact

Medium, on the deprecated `.inp` path only (the ladder has no `-estwin`). The
`.out` of an out-of-sample exercise is not the model the recursive forecasts
come from, and it is not the C's.

## Reproduction

`python3 bugs/BUG-0034-repro/repro.py` (exits 1 while open). WTI_IPC_ES_ext,
`1 0 -mean -forecast 24 -estwin 216`: the C, logL −929.72669923 on 215
observations; the port, −1211.144352 on 262.

## Root cause

`cli.py` fits `Model` on the whole series and passes `-estwin` only to
`write_recursive`.

## Fix

Fit on the window when `-estwin` is given, as the C, and take the `.out` and
the `.forecast` from that fit. Then add the battery's three `-estwin` cases to
`tests/test_deseason_as_the_c.py` / `tests/test_inp_path_as_the_c.py`.

## Validation

The repro exits 0; the three `-estwin` cases of the C's battery give its
numbers.

## Resolution (2026-11-28)

As the C: `estimate_w(estwin=)` takes the start from all of `w` and the
likelihood on the window (the binding's `g_estwin`, there since the copy of
`drvarma.c` but always 0; the pure-Python estimator the same), and returns the
window's residuals. `Model(estwin=)` estimates the seasonal dummies on the
window too, the `.forecast` goes from the end of the sample with the window's
parameters (residuals zero past it), and the `.recursive` comes from the same
fit, as the C's writer. The three `-estwin` cases of the C's battery give its
log-likelihood, iterations, estimates and forecast table line for line, and
its recursive forecasts to the sixth decimal (`tests/test_deseason_as_the_c.py`).
The pure-Python estimator reaches the C's logL too (−929.726699 on the
repro's case).
