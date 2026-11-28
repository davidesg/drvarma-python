---
id: BUG-0035
title: The port's .inp CLI dies with -diagar -diagcov at p > 1 (IndexError in the Wald blocks) and writes no .out
status: fixed
severity: medium
component: report
found_in: 0.3.4
fixed_in: unreleased (after 0.3.4)
reported: 2026-11-28
reporter: Claude — homologating -deseason with the C (BUG-0003)
tags: [inp-path, report, wald, homologation]
references:
  - bugs/BUG-0035-repro/repro.py
  - src/drvarma/report.py (_wald_blocks, _wald)
  - atsw-gui engines/drvarma src/diagnose.c (wald_test and its blocks)
  - atsw-gui engines/drvarma tests/banco (g1_ipc3_diag, g1_ipc3_ext_diag, pt_de_ext_diag)
---

## Summary

IPC3, `3 0 -mean -diagar -diagcov`: the C writes its `.out`; the port's CLI
dies in `report._wald` with `IndexError: index 17 is out of bounds for axis 0
with size 15`, and writes nothing. The Wald blocks index the full AR
matrices; with `-diagar` only their diagonals are parameters.

## Impact

Medium, on the deprecated `.inp` path only: a whole option of the C does not
run in the port's CLI. The estimation itself is fine; the report fails.

## Reproduction

`python3 bugs/BUG-0035-repro/repro.py` (exits 1 while open).

## Root cause

`_wald_blocks` builds the parameter indices of each block as if every AR/MA
matrix were full.

## Fix

Build the blocks over the parameters that exist, as `diagnose.c` does, and
check the `.out` against the C's on the battery's `-diagar -diagcov` cases.

## Validation

The repro exits 0; the battery's three `-diag` cases give the C's `.out`
(up to the presentation differences of `STATUS.md`).

## Resolution (2026-11-28)

`ar_index` / `ma_index` in `_wald_blocks` index a lag's m diagonal elements
when `diag_ar` / `diag_ma`, as the C's `test_last_*_significance`. The
battery's `-diagar -diagcov` cases give the C's Wald section and forecast
line for line (`tests/test_deseason_as_the_c.py`).
