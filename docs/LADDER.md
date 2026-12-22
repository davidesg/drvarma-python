# The ladder: fue's models as the input of a VARMA

drvarma is the third rung of the ladder fue → drtran → drvarma. drtran casts a
transfer network as a triangular VARMA, which needs a DAG. **A cycle is where
drtran ends**, and the way on is back to the ladder: drvarma takes the same
fue files as a general VARMA. It is not the best way to parametrise a VARMA,
but it is a good place to seed one. Each series arrives with its
autocorrelation already modelled, and **the univariate model is the yardstick
for forecasting**: a VARMA that cannot beat it has no reason to exist.

This module is the Python port of the C's ladder mode
(`engines/drvarma/src/escalera.c` in the atsw-gui monorepo, design in
`engines/drvarma/docs/DESIGN-v5-ladder.md`). The C is the oracle.

## Use

```python
from drvarma.ladder import Ladder, split

L = Ladder(["ES.pre", "FR.pre", "DE.pre"], p=1, q=0)      # cross orders
r = L.fit()                    # the gate, the diagonal system, the model
L.gate                         # per-series logL, sigma2, how far each file moved
L.lr_test()                    # cross dynamics against the univariates
L.forecast(24)                 # levels with 95% bands, per series

L = Ladder(files, 0, 0, diagcov=True, estwin=216)        # the univariates
L.fit(); rows, summary = L.recursive(24)                  # fixed-parameter, every origin
```

Options: `diagcov`, `redet` (re-estimate the deterministic terms, fixed at the
file by default), `fixarma`, `method` (1 exact, the default; 2 approximate, ξ truncated at 1e-3), `start`
(zero, ols, preliminary, echelon: `docs/ARCHITECTURE.md` §5), `estwin`,
`links` (below).

## The model

Each series `i` brings its univariate model from its file: Box-Cox with fue's
rescaling factor, deterministic terms, the non-stationary operator, the mean,
and the ARMA factors (seasonal and fixed-frequency ones included). On the
stationary series `w`:

    Phi(B) (w_t - mu) = Theta(B) a_t,        a_t ~ N(0, sigma2 Q)
    Phi_ii = phi_i(B) Phi_i(B^s)      Theta_ii = theta_i(B) Theta_i(B^s)
    Phi_ij = -SUM_k c_ij,k B^k        Theta_ij = -SUM_k e_ij,k B^k   (i != j)

**Restricted cross terms** (`links`, the C's `-links`, 2026-09-29). By default
every pair (i, j) carries the c and e coefficients up to p and q. With
`links="A<-B, C<-A"` only the named pairs do (B enters the equation of A); the
others are zero and are not parameters, so the LR against the diagonal counts
only the links. On IPC_ES_m10 + IPC_FR_msar, p = q = 1, `links="IPC_ES<-IPC_FR"`:
8 parameters, logL 81.114461, as the C (`tests/test_links.py`).

`zeros="AR2[A<-B], MA1[B<-A]"` fixes single cross coefficients at zero.

`rows="A(2,1), B(0,1)"` gives each equation its own cross orders, the row
degrees of the echelon form (`docs/ECHELON_PLAN.md`, stage 2).

The three compose. The LR against the diagonal counts only the free
coefficients (`tests/test_zeros.py`, `tests/test_rows.py`).

**The echelon form** (`echelon=(n_1, …, n_m)`) is Lütkepohl and Poskitt's
(1996) restriction table on route V's specifications. Each row's own ARMA has
degree ≤ n_r, the cross terms follow the table, and the contemporaneous
`AR0[r<-c]` makes A₀ lower triangular. The order of the series is part of
the model. Exact ML starts at Lütkepohl and Poskitt's stage II
least-squares estimates (`start="echelon"`, the default for this form), and
`drvarma.echelon.search` chooses the indices from the data. See
`docs/ECHELON_PLAN.md`, `docs/STUDY-echelon-search.md`,
`tests/test_echelon.py` and `tests/test_echelon_search.py`.

On route U's models (stage 4), a model's seasonal and fixed-frequency factors
are its row's factor: F_r(B)[A(B)w]_r = G_r(B)[M(B)a]_r. `own="free"` gives
each row a free AR(n_r)/MA(n_r) in place of the model's regular ARMA, and
`factor_test()` checks the factor by an LR against the same rows unfactored.
See `docs/ECHELON_PLAN.md` §4 and `tests/test_echelon_rowfactor.py`.

Q is normalised with Q11 = 1 (the likelihood concentrates sigma2). Standard
errors come from Mauricio's finite-difference Hessian (fdhess) at the optimum,
with BFGS kept, and said, if that Hessian is not positive definite or the
optimum is on the boundary (`-hessian bfgs` forces it; see
[STUDY-standard-errors.md](STUDY-standard-errors.md)).

**Nothing about a univariate model is re-implemented.** `fue.load` reads the
file: it is the reference parser, and it decides what a file is by its content,
not its name. `fue.cast_us.cast_us_py` gives each series its stationary series
and its expanded ARMA polynomials: the code fue estimates with, and the one
drtran-python uses too. A forecast goes back to the level with the pieces of
`fue.forecast`: deterministic terms, the operator, the inverse Box-Cox.

## The gate

Each series is fitted alone, on the common window of all the series. The
diagonal system is then **evaluated** at those optima, with Q_ii/Q_11 =
σ²_i/σ²_1. The identity is exact, and if it fails `GateError` is raised: a
gate that only prints a warning is not a gate. It also reports how far each
file moved: a genuine `.pre` is a fixed point (~1e-5, the rounding of its six
decimals).

## Alignment (BUG-2)

The same frequency and the same last date, or `LadderError`. The series are
aligned at the end and trimmed to the shortest stationary series. It is the
same rule as the C's `fuepre_check_alignment` and `drtran.cast.check_alignment`.

## One format

The multivariate drvarma `.inp` (one λ, d, D for m columns) is deprecated.
`split` writes one fue `.inp` per series. What was a run option of the old
path becomes part of each specification. With `mean=True, ar=P, ma=Q` and
cross orders P, Q, the ladder is the old full VARMA(P,Q): `tests/test_ladder.py`
checks that it reaches the same μ and φ as the old path.

## Parity with the C (`tests/test_ladder.py`)

| check | against |
|---|---|
| the gate, 1e-13 | the identity |
| σ² of each series; the AR(3)×SAR(1) of DE | fue's `.out` |
| logL: full covariance 143.245159, VAR(1) 160.828677, pass-through −724.199406, `-fixarma` 57.837680 | the C |
| the trimmed case (different lengths, same end) | the C |
| 3456 fixed-parameter forecasts, ≤ 2.3e-6 | fue (`fue_recursive_reference.csv`) |
| bands and recursive MAE/MAPE | the C's `.out` |
| ladder on `split` files = old VAR(1) with mean | the old path |

## Speed

The system's likelihood is `elf_c`, the compiled `elf` shipped in the binary
wheels (~250× the pure-Python port). fue's cast is pure Python, so the
stationary series of each model is computed once and cached. At each
evaluation only its ARMA polynomials are asked for, from `cast_us_py` on a
copy of the model without deterministic terms. On the CPI trio a diagonal fit
takes ~1 s, a VARMA(1,1) ~4 s, and 48 origins of recursive forecasts ~3 s.
`redet` is the slow one (~6 s), because the stationary series is rebuilt at
every evaluation.

## Which exact likelihood (`lik`), 2026-09-28

- **`elf`** (default) is Mauricio's AS 311, the one fue, drtran and drvarma
  estimate with.
- **`shea`** is Shea's AS 242: the objective and the reported ℓ.
- **`both`** optimises with elf and evaluates Shea at every point the
  optimiser visits. `lik_check` gives the number of points, the largest
  |ΔlogL| and the value at the optimum.

The two are independent algorithms for the same likelihood. With
`method=1`, the default (elf untruncated), they agree to rounding. With
`method=2`, elf's ξ truncation, `both` measures the truncation error.

Uses:
- a second optimisation path when a fit stops on the MA invertibility wall
  (drvarma C BUGS.md, bench case c2);
- a check of any result that matters.

Shea's residuals are one-step innovations, so the residuals, the forecasts
and the diagnosis always use elf's.
