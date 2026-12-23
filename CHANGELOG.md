# Changelog — drvarma

Exact maximum-likelihood estimation, forecasting and diagnostics of multivariate
VARMA models (Mauricio 1995 JASA / 1997 AS 311), pure-Python with an optional
compiled C engine.

## 0.5.0 — 2026-12-23

**The default `method=1` is the exact likelihood again, as designed.** The
line that turns the method into AS 311's tolerance was inverted from the
first drvarma in C, and the port followed it: `xitol = -1e-3 if method == 2
else 1e-3`, so `method=1`, the default, truncated the ξ sequence at 1e-3
and `method=2` was the exact one. The design (and fue, `eml`/`aml`) makes 1
the exact and 2 the approximate; drvarma C 5.0 fixes it, and the port with
it (`ladder.py`, `estimate_py.py`, `stderr.py`, the compiled API
`csrc/drvarma_api.c`, `cli.py`). Study: atsw-gui
`engines/drvarma/docs/ESTUDIO-xitol.md`.

- What moves: with an MA part, the logL by the size of the truncation bias
  (1e-5 to 1e-4 on the homologation cases); fits that end with an MA root
  at the invertibility wall can end at another point, since the optimizer's
  path no longer truncates. With q = 0 nothing moves. The gate already
  evaluated untruncated and does not change.
- The record: `tests/data/homologation.json` and `tests/data/inp_c/cases.json`
  are homologated with atsw-gui `6351982` (PR #261). The port equals the C on
  all 16 record cases, logL and iterations. The four route V cases on the MA
  wall move most: GS1 + FF -1740.636683 -> -1740.625367 (from zero) and
  -1740.622890 -> -1740.619051 (from ols), WTI + GS2 -1678.563622 ->
  -1679.508389, IPC + WTI -626.197302 -> -626.606876. The C bench's ARMA
  cases c2, c3 and c7 move from 66.896 to 66.207, from -871.324 to -871.017
  and from 134.230 to 134.204.
- drtran-python is not affected: it calls drvarma's primitives with
  `xitol=-1e-3` itself.
- Rehomologated against drvarma C 5.0 (atsw-gui, the same change).

## 0.4.0 — 2026-12-18

**fue >= 0.1.23.** The ladder casts with `cast_us_py(flip=False)`, new in
fue 0.1.23; with an older fue it stopped with `LadderError`, and the floor
said 0.1.16.

**BUG-0036: an own zero on route V no longer fails the ladder**, with the C
(its BUG-0011, atsw-gui #247, 3-dic-2026). The own part starts at the
univariate's regular polynomials and the zeros were applied to that start;
what was left could be non-stationary (the gas furnace's CO2, an AR(5),
without its B^5), and the diagonal system failed. Now that part starts at
zero, and `route_notes` says so in the C's words. Only with own zeros.

**The C's `-matrices` is this port's `identification_mv`** (atsw-gui #243,
2-dic-2026): R_k, S_k, Alavi's S_k(q) and Tiao and Box's stepwise
autoregression on the gate's stationary series, which the C now prints as a
block of its `.out`. `tests/test_homologation_c_matrices.py` pins the C's
numbers on two systems, and with `ATSW_GUI` reads the C's block number by
number against the port. No code of the port changes.

**The head of fuf's table in English**, with the C (atsw-gui, 30-nov-2026):
`QUARTER /MONTH` and `ANNUAL` for `TRIMEST /MONT` and `ANUAL`. The widths do
not move; the three reference tables change in those two lines only.

**fuf's FORECAST REPORT in the ladder's `.out`, as the C writes it.** After
its own forecast block the C writes fuf's table series by series: the last
H+1 observations with their period and annual variation and their exact
residual (ERR), then the H forecasts with their standard deviations. The port
did not. It does now, line for line the C's on the three price indices (from
the last datum and from an inner origin) and on an annual pair
(`tests/test_fuf_report.py`). With `-estwin N -O -1` its ERR column carries the
one-step errors of the observations that arrived after the window.

**`-O g`: the origin of the forecast report, as in the C (atsw-gui #231).**
The ladder forecast with fixed parameters from every origin
(`Ladder.recursive`), but the report always left from the end of the
estimation sample. `-O g` puts its origin at observation `g` of the first
series and `-O -1` at the current end of the data; `Ladder.forecast(L,
origin=...)` is the same in Python. The parameters and σ² stay the
estimation's. `-estwin N -O -1` is the tracking mode: new observations, the
same parameters, the forecast from the last datum. Without `-O` nothing
changes. On a VAR(1) of the three price indices the port writes the C's
`.forecast` number for number, from the last datum and from an inner origin
(`tests/test_origin.py`).

**`-deseason` is the C's again (BUG-0003).** The port had moved to Box-Cox →
d=1 → deseasonalization in 0.2.0; the C of record now does the same
(atsw-gui `engines/drvarma` BUG-0010). On the seven full-sample `-deseason`
cases of the C's battery the port gives its log-likelihood, iterations,
estimates and forecast table line for line (`tests/test_deseason_as_the_c.py`).

**`-estwin` estimates on the window, as the C (BUG-0034).** The port fitted
the whole sample for the `.out` and the `.forecast` and only the
`.recursive` used the window. Now `estimate_w(estwin=)` (both engines) takes
the start from all the data and the likelihood on the window, `Model(estwin=)`
estimates the seasonal dummies there too, and the three files come from that
one fit, as the C's.

**`-diagar -diagcov` writes its `.out` (BUG-0035).** The Wald blocks indexed
the full AR matrices and the CLI died with an IndexError.

With both, all 11 `-deseason` cases of the C's battery are the C's.

**One abi3 wheel per platform, for every CPython from 3.10 on (BUG-0031).**
The binary wheels were per minor version and stopped at cp314; on CPython
3.15 pip took the pure wheel and every fit ran on the port. Now the wheel is
`cp310-abi3` and is smoke-tested on cp310–cp315 (cibuildwheel 4.3.5, with
abi3audit). The pure `py3-none-any` wheel stays, for every platform without a
binary (free-threaded builds, 32-bit Windows, others).

**The compiled engine is the C of record (BUG-0002).** `csrc/` was an old
copy of the C: its `.inp` path (`estimate_w`, `Model`) had drifted from
atsw-gui's (the optimizer's line search, the boundary sentinel, the MA wall
count). Every vendored file is now atsw-gui's, identical, with `lib/lik` and
`lib/optim/lnsrch.c`, and with the compiled engine `Model` takes its fdhess
standard errors from the C itself (`estimate_w(hessian="fd")`): on six cases
of the C's battery the parameter table is the C's line for line
(`tests/test_inp_path_as_the_c.py`). The pure-Python `.inp` estimator is the
C's wherever there is an interior maximum; on the three cases whose search ends
on the MA wall it stops at another point of the wall, the property the ladder
already has, and they are checked with the compiled likelihood only (BUG-0033,
studied iteration by iteration: the paths agree to 1e-9 until they reach the
wall).

**The gate says when the diagonal system could not be evaluated (BUG-0020).**
With a univariate optimum whose own MA sits on the invertibility wall, the
diagonal system can fail the likelihood where each series alone passes; the
gate said "difference nan: the joint cast does not reproduce the univariate
models". It now says the system could not be evaluated, with the reason, and
names the MA factor on the wall: the univariate model to reconsider. The C
does the same (atsw-gui `engines/drvarma` BUG-0009). Only the message changes.

**DRVARMA_NO_ENGINE reaches `elf_c` and `marma_c` (BUG-0032).** Only
`estimate_w` read it, so the ladder went on computing in C while
`engine_backend()` said "python".

**The own MA factors, each read alone, are said when outside the circle** —
the C's `own_ma_outside` (atsw-gui #223). The likelihood is evaluated only
where the MA operator of the system is invertible, and the ladder does not
take the invertible form of a coefficient (BUG-0030), so an own factor can
end outside the unit circle read alone, which fue never estimates.
`Fit.own_ma_outside` lists them (series, kind, order, coefficient, inverse
root modulus); the report adds the C's block, line for line, and the command
line its warning. Nothing else changes. The C's muskrat and mink files are
now among the fixtures, and that case is in the homologation record.

**The ladder follows the C along the MA wall (BUG-0030).** Where the search
runs along the invertibility wall there is no interior maximum, and the port
did not end where the C does. Three causes, all in the port, found by tracing
both engines evaluation by evaluation:
- *The cast flipped the MA.* Each series is cast with fue's `cast_us_py`,
  which takes the invertible form of a regular MA(1) with |θ| > 1. The C's
  ladder does not: it builds the polynomial from the parameters and refuses
  the point. The port evaluated a model the C rejects. The ladder now asks
  for the cast without the flip (`flip=False`, **fue ≥ 0.1.23**; an older fue
  is said, in words), and no longer moves the result to an "invertible form".
- *The order of the parameters* is the C's: the ARMA of every series, then
  the deterministic terms, then the means. **`result.names`, `result.x`, the
  standard errors and the covariance matrix come in that order: read them by
  name.**
- *The ols seeds* are computed in the C's arithmetic (`_cls.py`): sums in
  sequence and the C's own LU, not numpy's.

Against the C's routes battery: the 64 US monetary cases (4 systems, 2
routes, VAR(1) to VAR(3) and VARMA(1,1), 2 starts) give the C's likelihood to
the sixth decimal and the C's iterations; so do 16 pairs with an MA. Four of
them are in the homologation record, with their iterations.

**Re-homologation with the C of November 2026, first part** (atsw-gui
#203–#219; the C is the oracle and both move together):
- **The default start is the C's**: `"ols"` with q = 0 and p > 0, `"zero"`
  with an MA (atsw-gui #207). From zero, exact ML stalled after two
  iterations on the US monetary VARs (BUG-0027, now fixed: its report is
  rewritten with the measured cause, the scale of the cross terms, and the
  two known limits). With an MA no start seeds it and `"ols"` is not better
  than zero. The echelon form keeps its own default for now.
- **`split(mean=True)` seeds the mean at the sample mean** of the stationary
  series, as the C's `-split` (its BUG-0007): seeded at zero, on series in
  levels the gate carried the level with the own AR, near a unit root, and
  the ladder ended 49 log-likelihood points below the `.inp` path's same
  VAR(1). The seeds are the C's to its six decimals.
- **`split`'s header fits fue's format** (the C's BUG-0001): the source's
  base name, cut at 88 characters. A longer free header line counts as two
  for fue, and the ladder rejected the file just written.
- BUG-0028 is fixed: the C now falls back to zero as the port always did
  (atsw-gui #203).
- `tests/test_homologation_c_0_4.py`, with the C's numbers.

**The mask of the deterministic terms: `det=` and `detbase=`** (the C's
`-det` and `-detbase`, atsw-gui #209). `redet` was all or nothing.
- `det` says which are re-estimated jointly: `"all"` (which is `redet=True`),
  a class (`seasonal`, `calendar`, `interv`, `trend`), `SERIES:class`, or a
  coefficient's name as the output writes it, which frees that term. A shock
  common to several series is its name in each. Only what the file marks as
  free is freed.
- `detbase` says where the fixed ones stay: `"file"`, or `"gate"` (estimated
  at the gate, series by series, on the common window, then held).
- **Changed by default, as in the C:** a series the common window trims has
  its deterministic terms re-estimated at the gate and held there. Until now
  they stayed at the values of the longer sample while its ARMA and mean were
  re-estimated on the short one. `detbase="file"` gives the old behaviour.
  Series that are not trimmed are unchanged.
- The mean is not part of it: it is estimated whenever the file estimates it.
- `tests/test_homologation_c_det.py`: every number is the C's, to 1e-5 (the
  IPC of Spain and France; the trimmed window; IPC and WTI with the Gulf and
  Katrina interventions).
- A name may write a date as the output does here (`step 8/1990`) or as the
  C's does (`step 8 1990`): the two engines still print it differently.

**Route V through the gate: `route="v"`** (the C's `-route v`, atsw-gui
#210–#212 and #219). The vector first (Tiao and Box) used to mean
specifications without univariate models. It now goes through the same gate
as route U: the univariate models first, always. They are the yardstick and
give the mean, the deterministic terms and the stationary series.
- Past the gate, each series' regular ARMA is replaced by a free AR(p)/MA(q):
  the whole VARMA(p,q) matrix is free. Its seasonal and fixed-frequency
  factors multiply its whole row, cross terms included (the row factor,
  until now the echelon form's only).
- The LR is against the same model without cross terms. `route_notes` says
  when the model does not contain a univariate's regular ARMA.
- **The seed is the whole matrix** (`start="ols"`, the default with q = 0):
  least squares of the VAR(p) give the diagonal and the cross terms, each
  row on the series filtered by its own factor; the MA starts at zero.
- `own_zeros` holds own lags at zero (Tiao and Box's simplification), and
  `factor_test()` is open to route V.
- **BUG-0029, fixed**: `factor_test()` freed in its alternative an own
  coefficient the model holds at zero, and tested that zero with the factor
  (3 degrees of freedom where there are 2). Found homologating with the C.
- `tests/test_homologation_c_route_v.py`: the C's numbers to 1e-5, and its
  iteration counts: the golden cases where routes U and V are the same
  model, the row factor on the diagonal, the VARMA(1,1) with a row factor
  (−924.846133), the monetary VAR(1), the gas furnace VAR(6), the row
  factor's test and the own zeros.

**The echelon form, as the C's `-echelon`** (atsw-gui #213–#217).
- `Ladder(files, echelon=n, route="v")` is the C's `-echelon`: the univariate
  models through the gate, then each row's own part replaced by a free
  AR(n_r)/MA(n_r). `own="free"` (the replacement before the gate) gives the
  same model and stays for now; `own="spec"` (files that already carry the
  own part) too.
- **Changed: the echelon form's default start is zero**, as in the C. Stage
  II is asked for with `start="echelon"`. With the indices the search
  chooses the two reach the same optimum; with larger ones stage II can
  start far worse (IPI, IPC and WTI at (2,1,1): logL −1421 against −858 from
  zero, in both engines).
- **Deprecated, to be removed in the next version**: `start="preliminary"`
  and `rows=`. Neither is in the C. `preliminary` gained over `ols` and
  `zero` in no measured case; `rows` is misspecified with unequal orders.
  `cross="residual"` (Jenkins and Alavi's 3.22 form) stays, only here for
  now: it is a model, not a start, and it is to be taken to the C.
- `tests/test_homologation_c_echelon.py`: the C's numbers to 1e-5 and its
  iteration counts, at (1,0), (1,1), (2,1) and (1,2) for IPC and WTI, with
  three and four series, with the stage II start, with the row factor's test
  on unequal indices and with own zeros.

**The record of the homologation** (`tests/data/homologation.json`,
`docs/HOMOLOGATION.md`). It names the C's commit the port was homologated
against, eleven cases with the C's command line, the port's call and the
number both give, and the sha256 of each vendored C source.
`tests/test_c_oracle.py` checks that the port gives every number (always),
that the C does (with `ATSW_GUI` and its binary at hand), that the fixtures
are the C battery's files, and that `csrc/` has not changed without the
record. `RELEASING.md` has the step. Until now nothing said which C the port
matched, and most tests still looked for a frozen copy of September.

**`start="ols"`: the original drvarma's start, in the ladder** (the C's
`-start ols`, escalera.c; atsw-gui #199). It is `init_varma` of the `.inp`
path: least squares of the VAR(p) on the stationary series. It is the
ladder's start plus the parameters of the relation:
- the cross AR terms take +Phi_k (Box and Jenkins);
- Q's covariances take the residuals' correlation in the ladder's
  normalisation, with the gate's Q_ii;
- the own models are never seeded, on either route (the ladder's principle,
  from art and mtram). On route V the diagonal fit has already estimated them.

The default stays `"zero"`. On the US monetary VAR the VAR(2) reaches
−1741.275477 from it, against −1793.05 from zero (BUG-0027), and the C gives
the same to 6 decimals (46 parameters within 6e-6). The full suite is
unchanged. `tests/test_start_ols.py`, and Jenkins and Alavi's muskrat and
mink in `tests/data/ladder`.

**The CCF is drawn by pyfug** (`pyfug.graphics.ccf`, pyfug >= 2.1.0 in the
`plots` extra): the suite's one CCF drawing, which lived here and which
drtran and sima borrowed — sima through `_draw_ccf_panel`, a private
function. `plot_ccf`, `ccf_default_lags`, `_ccf_scale` and `_draw_ccf_panel`
stay, as thin wrappers, so nothing that used them breaks.
`plot_residual_ccf(save_prefix=...)` writes each pair in vectors too (SVG,
PDF) besides the PNG. The computation (`diagnostics.ccf`, `qccf`) stays: the
engines use it and the core does not depend on pyfug; pyfug's tests pin its
copy to this one to the last bit. Nothing a user computes changes.

## 0.3.4 — 2026-11-16

**The HTML forecast page says a percentage only with logs (BUG-0026).**
`write_forecast_report` wrote the variations, their standard deviations, the
ERR column and the charts as 100·Δ/scale under "(%)" whatever lambda was: in
levels, 100 times the change. It now follows the `.forecast` (BUG-0025), fue's
page (fue BUG-0028) and atsw-gui's gui/sim: `(100 if lambda = 0 else 1)/scale`,
and "(%)" only with logs. With logs the page does not change.

The `test` extra declares pandas, which one of the tests imports.

## 0.3.3 — 2026-11-15

**The forecast table says a percentage only with logs (BUG-0025).** The
ladder's forecast table — the `.forecast`, the forecast block of the `.out`,
what sima's `forecast` shows — and the `.inp` path's wrote the period and
annual variations and their standard deviations as 100·Δ/refactor whatever
lambda was: in levels, 100 times the change, under a "mon%" heading. It is
now `(100 if lambda = 0 else 1)/refactor`, the rule of fuf, drtran and drvec.
The C had the same defect and is fixed with it (atsw-gui `engines/drvarma`
BUG-0005): the two print the same numbers. With every series in logs nothing
changes, header included.

**Files of different rescaling factors are warned of, as in the C.** The
ladder raises a `RuntimeWarning` with the words of the C's
`fuepre_warn_refactors` when the files of a system do not share a factor: a
coefficient between two series then carries their ratio.

## 0.3.2 — 2026-11-14

**macOS wheels for macOS 11, on Apple silicon and Intel.** The macOS wheels
are `macosx_11_0`, for arm64 and now also x86_64: GitHub retired the macos-14
runner on 2 November 2026, and the wheels are built on macos-15 (arm64) and
macos-15-intel with `MACOSX_DEPLOYMENT_TARGET=11.0`, the same floor as
atsw-gui's .dmg. Until now the only macOS wheel was `macosx_14_0_arm64`: an
Intel Mac, or one before macOS 14, got the pure wheel, and drvarma ran without
its compiled engine there. The GSL is compiled from source, static,
for 11.0, and `tools/check_macos_minos.py` stops the workflow if any Mach-O in
a wheel asks for a newer macOS than its tag. The code does not change.

## 0.3.1 — 2026-10-31

**Binary wheels for Python 3.14.** The wheels are built for cp310–cp314 (they
were cp310–cp313): on Python 3.14 pip used to install the pure wheel, and the
compiled engine never reached the interpreter current distributions ship (found
by the clean install test of atsw 2.1.0 in ten distributions). The code does
not change. cibuildwheel 2.22 → 3.4.1, the first line that builds the final
3.14; the free-threaded builds (cp314t) are skipped, and `DRVARMA_REQUIRE_ENGINE`
goes in `test-environment` too, which cibuildwheel 3 gives the test step.

## 0.3.0 — 2026-10-28

**Forecasting a VARMA from given parameters, unit roots allowed.**
`drvarma.forecast.forecast_given(phi, theta, sigma, w, a, L, mu=, const=,
det=, lam=, refactor=, z=)` forecasts Phi(B)(w_t - mu) = const + Theta(B) a_t
with no estimation and no stationarity asked of Phi(B). It is the entry point
for a model drvarma did not fit: drvec's VEC written in levels
(`drvec.to_levels_varma`, sima's decision that a VEC is forecast with the VARMA
system's code, one forecaster and not two). Phi(1) may be singular, and a
drift that is not of the form Phi(1) mu goes in `const`.
- It is the ladder's forecast with the univariate operator empty: the same
  recursion (`forecast_w`, which gains `const=None`), the same psi weights, and
  the same band, now two functions both use (`series_psi`, `lead_sd`, taken out
  of `Ladder.forecast` as they were). The level goes through fue's
  `_inv_boxcox`, with each series' deterministic path added back first.
- `z` is the band's multiplier: 1.96 by default, the ladder's; drvec passes the
  C's 1.959964.
- No number moves: `Ladder.forecast` is bit for bit the same (three ladders of
  the IPC fixtures, 24 steps, every field compared).
- Tests (`tests/test_forecast_given.py`): a stationary model against
  `forecast_w` and `forecast_level_variances`, a random walk with drift, a
  cointegrated pair, the Box-Cox at lambda = 0. drvec-python's
  `tests/test_levels.py` holds it to drvec's own `-f` on the C's ten
  `.forecast` goldens.

**GSL's eigensolvers, from the compiled engine.** `drvarma._engine.gensymmv(A, B,
sort="val_desc")` is `gsl_eigen_gensymmv` + `gsl_eigen_gensymmv_sort` (the
generalized symmetric-definite problem A v = l B v; eigenvectors as unit-norm
columns), and `drvarma._engine.eigen_nonsymm(A, balance=True)` is
`gsl_eigen_nonsymm` (the eigenvalues of a general matrix in GSL's order).
`gsl_available()` says whether they can run. They are for drvec's Python port,
whose Johansen start and reports must be GSL's bit for bit to reproduce its C
oracle: it looked for a system libgsl through ctypes, which Windows and macOS
without Homebrew do not have, and fell back to scipy, a few ulps off. The
engine links GSL on every wheel platform, so the bits now come with
`pip install drvarma`.
- No pure-Python fallback, on purpose: without the engine (or with
  `DRVARMA_NO_ENGINE`) they raise `EngineUnavailableError`, and the caller
  chooses. A GSL failure is a `numpy.linalg.LinAlgError`: the C wrapper turns
  GSL's error handler off for the call, so it never aborts the process.
- Tests (`tests/test_gsl_eigen.py`): bit for bit with the same libgsl called
  through ctypes on Linux x86_64 (320 random problems of each kind), to tolerance with
  scipy's `eigh` and numpy's `eigvals`, GSL's documented Vandermonde example.
- Minor version: new public API (as `elf_c` and `marma_c` came with 0.2.0).

**A full test run uses the compiled engine** (BUG-0023). Collecting
`tests/test_regression_bugs.py` set `DRVARMA_NO_ENGINE` for the whole pytest
session, so `pytest -q` (the CI's command) computed every test on the
pure-Python port and took well over 50 minutes. The variable is now set per
test of that module. What it hid: `test_stderr.py::test_review_case_against_ols`
anchored phi21's s.e. at 2.40 (2%), measured on the port; the engine gives
2.45 (the port 2.44). The anchor is 2.45 at the same 2%.

**Built on Windows from pip's temp directory, the engine compiles** (BUG-0024).
An install from git, or from the sdist, on Windows built drvarma without its
engine: `setup.py` handed cffi an absolute build directory, setuptools nested
the whole project path again under `build_temp` for the object file, and from
pip's temp directory that path passed 260 characters (`cl.exe` C1083). The
extension being optional, pip only warned. The directory is relative now, as
fue's. The binary wheels were not affected (cibuildwheel builds from a short
path). And with `DRVARMA_REQUIRE_ENGINE` set the extension is no longer
optional: a build meant to carry the engine (every binary wheel) fails instead
of installing the pure-Python port. Without it nothing changes.

## 0.2.1 — 2026-10-16

**The PyPI page says what the package is.** 0.2.0's summary still read
"Ships `sima`, an MCP server for LLM-driven VARMA analysis", and its keywords
"MCP", "sima", "MCP server", although 0.2.0 removed the server: sima is its
own package, `sima-tseries`. The README and the USER_GUIDE's install section
said "pure-Python" and sent the reader to build the C engine with GSL, when the
binary wheels carry it on every platform since 0.2.0. The README's relative
links (`docs/...`, `COPYING`) were broken on PyPI; they are absolute now.
No code changes.

## 0.2.0 — 2026-10-15

**The Windows wheels carry the compiled engine** (BUG-0022). Every
`win_amd64` wheel up to 0.1.7 shipped without `_drvarma_engine`: the Windows
build installed no GSL, the optional extension failed in silence, and the
smoke test skipped. On Windows drvarma computed with the pure-Python port,
20–250x slower. Now GSL comes from vcpkg, as fue's, and a binary wheel
without its engine fails the smoke test instead of skipping it. Found by the
atsw install preflight on every wheel platform.

**No MCP server.** The old sima on raw series (`drvarma.mcp_server`, the
`sima` command, `sima-legacy` since the assistant moved out) is gone, with
the `mcp` extra, `docs/DESIGN_MCP.md`, `docs/TOOLS.md` and its tests. The
assistant is its own package, `sima-tseries`, built on the ladder; drvarma
is the engine and delivers numbers. Whoever installed `drvarma[mcp]` for
sima installs `sima-tseries` now (atsw-suite must depend on it before this
release reaches PyPI).

**`LadderSeries.orders()` does not count fue's placeholder** (sima BUG-0001):
a side whose factors are all fixed at zero has order 0. A random walk is no
longer «AR 1».

**An install from git carries the bug register** (BUG-0021): `setup.py` runs
`tools/sync_material.py` on any build from a checkout. sima serves the register
as `sima://engine-defects`; installed from git it had none.

**The echelon form on route U: the row factor** is stage 4 of
`docs/ECHELON_PLAN.md` (§4). A model's seasonal and fixed-frequency factors
now multiply its whole row, F_r(B)[A(B)w]_r = G_r(B)[M(B)a]_r, and only its
regular ARMA is the row's own part, of degree ≤ n_r.
- `Ladder(echelon=n, own="free")` replaces each model's regular ARMA by a free
  AR(n_r)/MA(n_r): the univariate orders of a route-U `.pre` are not its
  index. `own="spec"` (default) keeps the file's and refuses one that does
  not fit, now naming the index it needs.
- `echelon.stage2`, `residuals` and `search` take `filters=`, each row's
  factor: row r is fitted on (F_r/G_r)(B) w (`echelon.row_filter`). The
  stage II start uses them.
- `Ladder.factor_test()` is the factor's LR test: against the same rows with
  every position the factored product reaches free, started at this fit's
  likelihood.
- `ladder.search_row_factors(series)` is the index search on route U, in
  passes. The first uses the univariate factors and the next ones those of
  the exact-ML fit of the previous choice, until the choice repeats.
- `LadderSeries.split_polynomials()`, `regular_orders()`, `has_row_factor()`,
  `factor_support()`, `with_regular(k)`, `without_row_factor()`.

Why the factor and not the univariate model on the diagonal: with the
operator on the diagonal, the table's high cross lags lose their meaning and
the forms stop nesting. On muskrat and mink, (3,1) ended below (2,1).

`docs/STUDY-echelon-rowfactor.md` measured it on stage 0's systems, quarterly,
with annual factors (18 cells × 50 replications):
- from the stage II start, no fit ends below the truth (design note §8's
  identification worry is not borne out);
- the search in passes finds the indices in 84–100 % of 16 of the 18 cells.

Tests: `tests/test_echelon_rowfactor.py`:
- the split;
- the cast against the product by `np.convolve`;
- the row filter;
- a quarterly system recovered within 3 SE, the factors included;
- the filtered search;
- `own="free"`;
- `factor_test`, a fixed-frequency factor included.

**The echelon index search and its start (`drvarma.echelon`)** are stage 3b
of `docs/ECHELON_PLAN.md`: Lütkepohl and Poskitt's (1996) stages I–II.
- `echelon.search(w, n_max=3)` fits a long VAR(h) (h by AIC), then least
  squares on each candidate's echelon form, with one round of Hannan and
  Kavalieris' residual correction. It chooses the indices by SC, over every
  candidate while there are at most 256, by HK's two steps beyond. It
  returns the criterion table (`Search.text()`) and every fit.
- `Ladder(echelon=n)` now starts exact ML at the stage II estimates
  (`start="echelon"`, the form's default): own and cross terms, A₀ and Q.
  MA roots that least squares leaves outside the unit circle are pulled to
  0.95 (`echelon.pull_inside`). The plain Ladder keeps the C's zero start.

`docs/STUDY-echelon-search.md` measured it on stage 0's grid:
- the true indices are found in 80–97 % of the generic replications on
  average, rising with nobs (stage 0's univariate seed: 0–49 %);
- SC beats HQ, which overfits;
- the residual correction is what makes the search improve with the sample;
- from the stage II start, no fit ends below the true parameters. From
  zero, 20 % of (2,2,1)'s did.

Tests: `tests/test_echelon_search.py`.

**The echelon form (`Ladder(echelon=(n_1, …, n_m))`)** is stage 3a of
`docs/ECHELON_PLAN.md`: Lütkepohl and Poskitt's (1996) reversed echelon form.
The index table decides which cross coefficients are free:
- the cross AR sits at the high lags n_r − n_rc + 1..n_r;
- the cross MA at lags 1..n_r;
- for c < r with n_c > n_r, a contemporaneous `AR0[r<-c]`.

A₀ = M₀ = I − (the AR0 terms) is lower triangular, and the cast hands elf
the standard form A₀⁻¹(·). Each series' own ARMA comes from its spec (route
V) and must have degree ≤ its index. A `.pre` with seasonal factors was
refused here; stage 4 (above) takes it. `zeros` and `links` restrict
the form further, while `rows` and `cross="residual"` do not apply. The
`.out` says the indices. Tests (`tests/test_echelon.py`):
- LP's (1,2,1) table;
- the cast against −A₀⁻¹A_k;
- equal indices are the VARMA(n, n);
- a simulated (1,0) system is recovered within 3 SE, AR0 included.

**Cross orders per equation (`Ladder(rows=)`)** are stage 2 of the echelon form
(`docs/ECHELON_PLAN.md`): `rows="A(2,1), B(0,1)"` or a dict. Equation A's
cross AR runs to lag 2 and its cross MA to lag 1, on every linked pair. Rows
not named take (p, q), and p, q become the largest orders. `links`, `rows`
and `zeros` compose, and the `.out` lists rows and zeros. These are the row
degrees of the echelon form without its restriction table, so the model is
not identified on its own. Tests: `tests/test_rows.py`. The C has no row
orders: the parity is by equivalence with `zeros` and `-links`.

**The LR against the diagonal counts what is free (BUG-0017).** Its df was
(p + q) per linked pair even with `zeros`. It now counts the free cross
coefficients, and so matches the `npar` difference.

**An overflowing log-variance no longer aborts a fit (BUG-0018).** A
line-search step with log(Q_ii/Q_11) > 709 raised `OverflowError`. The point
is now inadmissible, as in the C.

**A singular Hessian falls back to BFGS (BUG-0019).** An fdhess Hessian with a
zero eigenvalue, i.e. an unidentified coefficient, passed the Cholesky check
and then raised `LinAlgError` out of the fit. It now falls back to BFGS, and
the reason given is "the Hessian is singular: some coefficients are not
identified".

**The residual diagnosis and the line search follow the C (BUG-0016;
BUG-0015 closed).** On 2026-10-11 atsw-gui moved the multivariate diagnosis
of drvarma, drtran and drvec into one place, `lib/diagmv` (drvec BUG-42),
and fixed `lnsrch` (BUG-41). The port does the same:
- **Hosking's Q**: freq + 2 lags (10 for non-seasonal data) in the `.out`
  too, where it was floor(sqrt(n)). Its df is m^2 s - k, and the `.out`
  prints that line.
- **Multivariate Jarque-Bera**: Lütkepohl's, on residuals standardised by
  the symmetric square root of Sigma, with the skewness and kurtosis parts
  printed. It was a sum of univariate JBs, which over-rejects when the
  residuals are correlated.
- **Per-series Ljung-Box**: subtracts p + q.
- **`lnsrch`**, in `_qnewt.py` and in the wheel's C, returns the objective
  at the point it returns when it gives up.
The diagnosis block and the correlograms are byte-identical to the
atsw-gui C (`tests/_cdiag.py`).

**The MCP v1 says its limitations (BUG-0011, 0012, 0013).** sima supersedes
the raw-series path, so they are documented rather than rebuilt:
- `characterize_series` warns when the one-λ, d = max(dᵢ) consensus
  over-differences a series or imposes another λ, and points to sima;
- its Engle-Granger notice says it is a hint (ADF critical values, first
  series as dependent) and that Johansen, in drvec, decides;
- `diagnose` and `generate_forecast` say the harmonic coefficients are not in
  k nor in the bands.
Test: `tests/test_bug_0011_0013_limitaciones.py`.

**The "auto" deseasonalization decides with art's identification test, the
HAC F** (art BUG-0206). drvarma and art share the mechanism:
`deseason.seasonal_f_hac` is a port of `art.seasonal_detection` (it gives
art's F and p to 1e-9). art's size-and-power study
(`research/seasonal_test`) chose it for identification for its power; it is
liberal on white-noise differences (28% at n=120), a cost accepted in a
screening step. `info["f_stat_ols"]` keeps the C's OLS F for parity.

**Fix — BUG-0003: the seasonal adjustment is log -> d=1 -> deseasonalization,
as art.** It was d=1 -> deseasonalization -> log: the pattern was estimated on
the differenced levels and subtracted from them. Now
`deseason.deseasonalize` estimates and removes it on the Box-Cox scale, and
`deseason.reseasonalize` puts it back there. `Model`, its forecast and bands,
both forecast reports, the recursive forecast and the MCP check use them. The
dummies equal art's `detect_seasonality` (1e-14 on IPC3), and the annual rate
(TLVA) of a forecast is free of them exactly. The C still adjusts the levels
(untouched, pending drvarma-v5); the 13 binary-parity tests with
`-deseason` are a declared strict xfail (`tests/_bug0003.py`). Tests:
`tests/test_bug_0003_log_primero.py`; measurement: `tools/deseason_order.py`.

**Fix — BUG-0015: Hosking's Q subtracts the estimated ARMA coefficients.**
It used `df = m²·s` on the residuals of a fitted model, and rejected
0.3-1.5% of the time at a nominal 5% (`tools/hosking_size.py`).
- `hosking_q(res, s, k=0)` and `qccf(..., k=0)` give `df = m²·s − k`, with a
  `nan` p-value when no degree of freedom is left.
- `Model.n_arma()` feeds `Model.diagnostics` (the MCP `diagnose`) and the
  `.out`, which now prints `Q(m²(s−p−q))`.
- `Ladder.n_arma()` counts each series' own ARMA coefficients plus the free
  cross ones, for sima.
On 150 simulated VARMA(1,1) the test now rejects near its 5%. The C engine
(`diagnose.c`) still uses `m²·s`: pending on the drvarma-v5 branch. Test:
`tests/test_bug_0015_hosking_gl.py`.

**Docs — BUG-0004: the pure-Python fallback is the full VARMA(p,q).** The
`_engine` docstrings still said «q=0 only» / «exact VAR only», from before the
MA part was ported; the port gives the C engine's logelf and iterations.
Test: `tests/test_bug_0004_respaldo_varma.py`.

**Fix — BUG-0005: drvarma says when it falls back to the pure-Python port.**
Where no binary wheel exists (Intel Mac, macOS < 14, Python 3.14, Windows on
ARM) pip installs the `py3-none-any` wheel, and `estimate_w`, `elf_c` and
`marma_c` used the port in silence: same results, 20-250x slower. The first
fallback in a process now warns (`RuntimeWarning`, with the import error);
the ladder's own warning is that same one, so it is not printed twice.
`DRVARMA_NO_ENGINE=1` asks for the port and stays silent.
`drvarma.engine_backend()` returns `"c"` or `"python"` and
`drvarma.engine_load_error()` the cause, as in fue (BUG-0024). Tests:
`tests/test_bug_0005_respaldo_avisa.py`.

**Cross coefficients fixed at zero** (`Ladder(zeros=)`): by the names the fit
prints, `"AR3[A<-B], MA1[B<-A]"`. It is Tiao and Box's simplification by
coefficient, finer than `links`: zeroing a pair's every coefficient is the
same model as unlinking it, which pins the C's `-links` value. Python only for
now; the C has `-links`. Tests: `tests/test_zeros.py`.

**Tiao and Box's stepwise autoregression and Box and Tiao's canonical
analysis** (`identification_mv`):
- `stepwise_ar` / `stepwise_order`: the AR(l) fits by least squares on a common
  sample, the last coefficient matrix with its t-ratios, M(l) (4.3) with m²
  d.f., and the residual covariance matrices. They reproduce Tiao and Box's
  (1981) gas furnace M(l) (Table 12(b), l ≤ 8 to the printed digit), and the
  residual covariances and indicator symbols of every fit in Table 14.
- `canonical` / `canonical_from_moments`: the components of a VAR(p) ordered by
  predictability, with unit-variance scaling and, for p = 1, the variance
  components. They reproduce Box and Tiao's (1977) Tables 4.2 and 4.3 from the
  printed hog-data moments.
- `LadderSeries.levels()`: the transformed levels, without the regular
  differences.

The data are in `tests/data/tiao_box/` (Series J, with its source), and the
tests in `tests/test_tiao_box.py`.

**The residual CCF's P has GraphMaker's degrees of freedom**
(`plot_residual_ccf`): 4(K - (p + q)), as GraphMaker discounted the orders;
when none are left the label says so. The default lags keep at least 2 beyond
p + q (drvus' window moves up for long models in annual data).

**The CCF is GraphMaker's** (`plots._draw_ccf_panel`, `plot_ccf`,
`plot_residual_ccf`): the CCF Treadway approved — GraphMaker's
`ccfgrafico.cpp`, the same as drvus' `ccf2_1.eps` and atsw-gui's
`lib/ccfplot`, which drtran's C GUI draws with. Bars at 21 % of the lag step,
dotted +-2/sqrt(N) bands, a dashed vertical at lag 0, the title with the series
leading at k > 0 first ("A - B"; drtran's "input - output") and Hosking's
portmanteau centred below, labelled P with its degrees of freedom, as
GraphMaker did (not Ljung-Box's Q). Scale 0.4 / 0.6 / 0.8 / 1.0 with marks
every half; GraphMaker's lags by frequency (`ccf_default_lags`: 7 a year, 15 a
quarter, 12 a month). `plot_ccf(names=)` now names (w1, w2) in order.

**The CCF panel takes a band** (`plots._draw_ccf_panel(band=)`): a scalar
or one value per lag, default drvus' 2/sqrt(N) — for a series that is not
white (Bartlett's band of Jenkins and Alavi's (3.13)). And
`identification_mv.two_sided`: one pair of R_k or S_k as a two-sided function
over -K..K, drvus' CCF layout (for R_k it is `diagnostics.ccf`, to 1e-12). And
`identification_mv.haugh`: Haugh's (1976) S*, the independence test of two
prewhitened series from their cross correlations only (chi2, 2K + 1 d.f.),
in total and by side (k > 0, k < 0: who leads).

**The cross MA in Jenkins and Alavi's residual-model form** (`Ladder(cross=
"residual")`, their (3.22) w - c = u(B)u*(B)alpha): row i of the MA is the
univariate MA of series i times row i of U*(B) = I - SUM U_k B^k, checked
against the matrix-polynomial product to 0. The same as the additive form
(the default, as the C) when the univariate models have no MA factors (ES/FR:
equal to 1e-9). When they have, a different candidate: on m6, where every
univariate model has an MA, the residual form converged INSIDE in about half
the iterations where the additive form stopped on the MA invertibility wall
(EI/EP q=1: -624.67 interior vs -619.85 on the wall; all six series q=1:
-1729.11 vs -1724.79 with two roots on the wall).

**The ladder can start the cross terms at Jenkins and Alavi's preliminary
estimates** (`Ladder(start="preliminary")`): the cross MA from the cross
covariances of the diagonal system's residuals (`identification_mv.
residual_ma_preliminary`, their theta_ij,k = -r_ji(k) with the variances
kept), the cross AR from the multivariate Yule-Walker equations on the
stationary series (`identification_mv.yule_walker`), the innovation covariance
from the residuals'. If that start is not admissible, zero, and `start_used`
says so. Measured: the same optimum as from zero on ES/FR (1,1), ES/WTI (1,0),
ES/FR with one link and m6 (1,0), in fewer iterations in three of the four
(24→18, 32→28, 21→17); m6 does not change, so its path gap was not the start.

**Jenkins and Alavi's (1981) identification statistics**, `drvarma.identification_mv`:
the correlation matrices R_k (Bartlett's standard errors, or 1/sqrt(n) for
prewhitened series), the partial correlation matrices S_k by the multivariate
Yule-Walker equations, Alavi's q-conditioned S_k(q), their determinants and the
+ - . table. Checked: with one series S_k is the PACF (6e-16); S_k cuts off
after 2 on a VAR(2), R_k after 1 on a VMA(1), and on a VARMA(1,1) S_k(1) cuts
off after 1 and S_1(1) estimates Phi_1 while S_k does not cut off. Phase 1 of
sima's `docs/DESIGN-jenkins-alavi.md`, Python first.

**The bug register ships inside the package** (`drvarma/material/bugs/`,
copied by `tools/sync_material.py`, which the publish workflow runs before each
build) and `drvarma.register.bugs_dir()` finds it, installed or in the working
tree. sima serves it as `sima://engine-defects`.

**`Ladder.irf_fevd_bands` also returns the FEVD band at every horizon**
(`fevd_lo_h`, `fevd_hi_h`, H x m x m), for sima's figure; `fevd_lo`/`fevd_hi`
(the last horizon) are unchanged.

**Restricted cross terms: `Ladder(links=)` and the CLI's `-links`**, as drvarma
C's `-links` (atsw-gui e08bb23). `links="A<-B, C<-A"` (or a list of pairs)
keeps the cross dynamics only on those pairs; the others are zero and are not
parameters, and `lr_test` counts only them. Every pair named is the
unrestricted model to 1e-10; one link on the ES/FR pair gives the C's
logL 81.114461 with 8 parameters, reached again from the full model's
optimum (`tests/test_links.py`).

**termcode 3, one reading, and the MA wall in `Model`** (BUG-0010). The package
read termcode 3 two ways: "AT the optimum" in `estimate_py`, "not a maximum"
in the report. The report now states the fact and how to tell an optimum from
a stall (re-estimate from the values). `Model.ma_boundary`/`ma_nroots` report
MA inverse roots within 5e-5 of the unit circle, as the ladder and the C;
`Model.converged` is False there, and the report writes the C's "OPTIMIZER
STOPPED at the MA invertibility boundary". BUG-0009, and the old server's half
of BUG-0008, are not patched: that server is `sima-legacy` from 0.2.0.

**The MA wall: one tolerance for both sides.** A stop with an MA inverse root
within 5e-5 of the unit circle is reported as on the wall, as in the C
(atsw-gui lib/lik MA_WALL_TOL). chekma already accepted up to 1 + 5e-5, so a
root at 1.000048 was reported and one at 0.99999999 was not, though both are
the same fact. The note now reads "within 5e-5 of the unit circle".

**Shea's likelihood in pure Python.** `_as242.py` ports multshea.c (AS 242)
line by line, as `_as311.py` ports elf. `marma_c` uses it when the compiled
engine is not built, so `Ladder(lik="shea"|"both")` also works without it. It
reproduces `marma_c` to 1e-14 relative on the logL, with the same refusals.

**The ladder: fue's univariate models as the input of a VARMA.** The Python
port of drvarma 5.0's ladder mode (C, in the atsw-gui monorepo), with the C as
the oracle. `drvarma.ladder` and the CLI:

    drvarma F1.pre F2.pre [...] p q [-diagcov] [-redet] [-fixarma] [-m M] [-o NAME]
                                    [-forecast H [-estwin N]]
    drvarma -split FILE[.inp] [-mean] [-harmonics] [-ar P] [-ma Q] [-scale F] [-dir D]

- **What it is.** Each series brings its univariate model from a fue file, a
  `.pre` (an optimum) or an `.inp` (a specification), recognised by its
  content. The model sits on the diagonal of the VARMA; p and q are the orders
  of the cross dynamics. Nothing about a univariate model is re-implemented:
  - `fue.load` reads the file;
  - `fue.cast_us.cast_us_py` gives each series its stationary series and
    its ARMA polynomials;
  - `fue.forecast`'s pieces take a forecast back to the level.
- **The diagonal gate stops the program.** Each series is fitted alone, and
  the diagonal system is evaluated at those optima: the two must agree
  exactly (`GateError`). BUG-2: series with different frequency or last
  date are refused.
- **Forecasting.** `forecast(L)` and, with `estwin`, fixed-parameter
  forecasts from every origin (`recursive(H)`), with an out-of-sample
  evaluation. The univariate models are the yardstick a VARMA has to beat.
- **One format.** `split` converts the multivariate `.inp`, now
  **deprecated**, into one fue `.inp` per series. The old CLI path prints a
  one-line note.
- **Parity with the C** (`tests/test_ladder.py`, 17 tests, ~7 s with the
  compiled engine):
  - the gate (1e-13), and σ² and coefficients equal to fue's `.out`;
  - the log-likelihood of the full-covariance, VAR(1), pass-through and
    `-fixarma` models to 1e-6;
  - fue's fixed-parameter forecasts, 3456 values within 2.3e-6;
  - the C's bands and recursive evaluation;
  - the ladder on `split` files equals the old path's VAR(1) with mean.
- **Speed.** The system's likelihood is the compiled `elf` (`elf_c`, in the
  binary wheels). The stationary series of each model is cached, and only
  its polynomials are recomputed at each evaluation.
- **New dependency: `fue>=0.1.16`,** the reference parser, with wheels.
- **Shea's exact likelihood beside elf: `Ladder(lik="elf"|"shea"|"both")`**
  (CLI `-lik`), and `drvarma._engine.marma_c`.
  - **What it is.** Shea's AS 242 (1989) had been in `csrc` since 1996,
    compiled and never called. It is the independent benchmark in
    Mauricio's papers.
  - **The same rules as the C engines' `-lik`** (atsw-gui `lib/lik`; the
    `csrc` copy of `multshea.c` is synced from there, with its underflow
    fix):
    - Shea is always exact;
    - the MA frontier is elf's;
    - the residuals stay elf's, because Shea's are innovations and the
      forecasts need exact residuals.
  - **`both`** optimises with elf and evaluates Shea at every point, and
    reports the largest |ΔlogL| in `Ladder.lik_check` and in the report.
  - **Measured.** Python and the C oracle give the same ℓ (92.566119 on the
    ES/FR pair; −1752.522249 on m6). With Shea the m6 gate closes to 0.
    With `method=2`, elf and Shea agree to 7e-13 at every point.
  - **Needs the compiled engine.** The pure-Python port of Shea is still to
    be written, and will be validated against `marma_c`.
  - Pinned in `tests/test_shea.py`.
- **The optimiser's stop, as the C writes it.**
  - **The report block.** The ladder report now has the C's
    `OPTIMIZER … after N iterations` block, line for line.
  - **A stop on the MA wall.** With MA inverse roots at modulus >= 1, it
    says `OPTIMIZER STOPPED at the MA invertibility boundary` and
    `MA boundary: k of n inverse roots at modulus >= 1`.
  - **The data.** `Fit.ma_boundary`, `Fit.ma_nroots` and `Fit.fk`. It
    states facts and gives no verdict: studying the situation is sima's job.
- **The gate is evaluated with the untruncated likelihood,** whatever
  `method` says, as the C does since atsw-gui 2026-09-28. Pairs of m6 failed
  it by up to 0.0018 because of elf's ξ truncation; they now close to 1e-13.
  The m6 pin moves from −0.000428 to exact.
- **IRF/FEVD bands for the ladder model: `Ladder.irf_fevd_bands(H)`.**
  - Monte Carlo from N(estimate, covariance): each draw is rebuilt through
    the ladder's cast, univariate factors and cross terms together.
  - Draws that are non-stationary, non-invertible or have a Sigma that is
    not positive definite are discarded and counted.
  - The covariance of the estimates is kept as `Fit.cov`, from the same
    Hessian as the SEs.
- **`Ladder.refit(x)`** re-optimises the requested model from a given point,
  without the gate. With it a study can restart from where a fit stopped,
  e.g. with the MA roots pulled inside the wall.
- **Standard errors from fdhess by default** (`drvarma.stderr`). This is
  Mauricio's finite-difference Hessian at the optimum, from the published code,
  where it had been left commented out. It replaces the BFGS Hessian the search
  accumulated, in both paths. `hessian="bfgs"` / `-hessian bfgs` keeps the old
  behaviour.
  - Decided by `docs/STUDY-standard-errors.md`: fdhess matches the exact GLS
    within 0.35 % and OLS within 1 %, including series of very different
    scales. BFGS was off by up to 1483 % and depended on the start (t = −99 in
    the review's IPC/WTI case, instead of about −1.1).
  - The method in use is written in every report and in `export_fit`. If the
    optimum is on the boundary or the Hessian is not positive definite, BFGS
    is kept and the report says why.
  - In the `.inp` path, `qq[1,1]` (the flat direction Q → cQ) is held fixed
    and is reported as `(normalised)`, with no standard error.
  - The BFGS fallback applies only if the search iterated. raxopt starts at
    the identity, so a search that did not move has no BFGS Hessian. Then
    there are no standard errors, and the method reads `none (…)`.
- **The assistant leaves the engine.** The MCP assistant is now its own
  package, **sima-tseries**, built on the ladder, and it owns the `sima`
  command. The old server on raw series stays here, deprecated, as
  `sima-legacy`. The engine API it calls is declared:
  - `drvarma.ladder`;
  - `diagnostics.ccf`, `qccf` and `hosking_q`;
  - `irf.oirf` and `fevd`.

## 0.1.7 — 2026-09-26

**El optimizador se colgaba para siempre con un objetivo NaN o infinito**
(BUG-0006). La búsqueda lineal (`lnsrch`, Dennis-Schnabel) decide con
comparaciones si acepta o abandona el paso, y con un NaN todas son falsas: el
bucle giraba sin error ni salida. Un infinito llegaba al mismo sitio un paso
después. Estaba en el motor C empotrado y en su puerto en Python (`_qnewt`), que
es también el optimizador de drtran; drtran lo sufrió con datos reales —hora y
media— y lo había tapado sólo en su función objetivo. Ahora un valor no finito
es un punto inadmisible: el paso se acorta sin interpolar y la búsqueda se
rinde en el paso mínimo. **En el uso normal no cambia ningún número**: la suite
de drvarma y la de drtran, que optimiza con este código, dan los mismos
resultados.

**`chisq()` del motor C** (BUG-13 del conjunto): la copia empotrada era la única
de las cuatro vigentes sin el arreglo, y con 30 o más grados de libertad y el
estadístico por debajo de su media devolvía el complemento. Sin efecto en el
paquete Python —ningún código la llama; los p-valores salen de scipy—: es la
sincronización del fichero compartido.

**Empaquetado:** `pyproject.toml` volvió a ser TOML válido —en `master` el
paquete había dejado de poder construirse— y declara que trae el servidor MCP
`sima`.

**Pruebas:** diez tests de `test_regression_bugs.py` construían su JSON con el
`repr` de escalares de numpy, que con numpy 2 no es JSON: fallaban en toda
instalación limpia. Encontrado probando la 0.1.6 en contenedores limpios de
Python 3.10–3.13 y Alpine.

**Registro de defectos** (`bugs/`): nuevo, con BUG-0001…0006. Siguen ABIERTOS
BUG-0001 (la fase estacional en el motor C autónomo), BUG-0002 (las copias de
las fuentes C derivan), BUG-0003 (el ajuste estacional en niveles), BUG-0004
(un docstring) y BUG-0005 (el respaldo en Python entra sin avisar).

## 0.1.6 — 2026-08-10

Corrige el silenciado de 0.1.5: el aviso salta al CONSTRUIR FastMCP, no al
importarlo. Filtro a nivel de módulo, comprobado con -W always.

## 0.1.5 — 2026-08-10

Limpieza para una versión estable. Sin cambios en el motor ni en sima.

- **`__version__` se lee de los metadatos** en vez de una constante escrita a
  mano, que decía `0.1.1` con la 0.1.4 instalada.
- **Silenciado el aviso de `pydantic_settings` al arrancar sima**, acotado a ese
  aviso: no toca el protocolo, pero puede leerse como un fallo.

## 0.1.4 — 2026-08-10

Documentación y metadatos. Sin cambios en el motor ni en sima.

- **`docs/TOOLS.md`, generado de los docstrings**: las **15** herramientas de
  sima, que no tenían referencia. Documento e instrucción del modelo son el
  mismo texto por construcción.
- `[project.urls]` gana **Documentation** --el campo que PyPI muestra más
  arriba-- y **Changelog**, comprobados vivos antes de declararlos.
- El `MANIFEST.in` deja de distribuir `STATUS.md` y `PURE_PYTHON_PLAN.md`, que
  son notas de trabajo.

## 0.1.1 — 2026-07-27

Release-infrastructure homologation with the ATSW suite. No functional changes.

- First release built and published by **GitHub Actions trusted publishing**
  (OIDC, `publish.yml` on `v*` tags), matching `fue` / `art-tseries` / `atsw`.
  The 0.1.0 artifacts were uploaded by hand; 0.1.1 are CI-built and reproducible.
- Repository wired to `github.com/davidesg/drvarma`.

## 0.1.0 — 2026-06

Initial PyPI release. Pure-Python port of Mauricio's exact-likelihood VARMA
algorithm: `Model(series, p, q).fit()`, forecasting with error bands, impulse
responses, FEVD, residual diagnostics (Hosking Q, Jarque–Bera), volatility, HTML
reports, plots and a CLI. Optional CFFI C engine (`drvarma[c-engine]`).
