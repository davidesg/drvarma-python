"""High-level Model API: specification, fit (via the C engine), results."""

import numpy as np
from . import transform


class Model:
    """A VARMA(p,q) model specification with Box-Cox/differencing transform.

    Parameters
    ----------
    series : MultiSeries
    lam, d, D : Box-Cox lambda and regular/seasonal differencing orders
    scale : rescale factor after Box-Cox (default 100, as the C engine)
    p, q : AR, MA orders
    include_mean : estimate a mean/drift term
    diag_ar, diag_ma, diag_cov : diagonal restrictions
    method : 1 = exact ML, 2 = approximate
    twostep : Hannan-Rissanen initialisation (q>0 only)
    """

    def __init__(self, series, lam=0.0, d=1, D=0, scale=transform.DEFAULT_SCALE,
                 p=0, q=0, include_mean=False,
                 diag_ar=False, diag_ma=False, diag_cov=False,
                 method=1, twostep=False, deseason=None, hessian="fd",
                 estwin=None):
        self.series = series
        self.lam, self.d, self.D, self.scale = lam, d, D, scale
        self.p, self.q = p, q
        self.include_mean = include_mean
        self.diag_ar, self.diag_ma, self.diag_cov = diag_ar, diag_ma, diag_cov
        self.method, self.twostep = method, twostep
        self.deseason = deseason            # None | "auto" | "force"
        # -estwin (BUG-0034): the first `estwin` RAW observations for the
        # estimation (and the seasonal dummies); the rest of the sample is used
        # only by the forecast, from its end, with the window's parameters.
        self.estwin = estwin
        # Standard errors: "fd" (Mauricio's fdhess AT the optimum, drvarma.stderr)
        # or "bfgs" (the Hessian raxopt accumulated, the C's default until 5.0).
        # fd is the default because the study (docs/STUDY-standard-errors.md)
        # says so: it matches the exact GLS and OLS; BFGS did not.
        if hessian not in ("bfgs", "fd"):
            raise ValueError("hessian must be 'bfgs' or 'fd'")
        self.hessian = hessian
        self.se_method = None
        self.result = None
        self._dummies = None
        self._deseason_info = None

    @property
    def estwin_eff(self):
        """The estimation window in the stationary series (the C's g_estwin),
        or None. As the C: estwin - d - D*s, ignored out of [p + 1, nobs]."""
        if not self.estwin:
            return None
        nobs = self.series.nobs - self.d - self.D * self.series.freq
        eff = self.estwin - self.d - self.D * self.series.freq
        return eff if self.p + 1 <= eff <= nobs else None

    def prepare(self, scale=None):
        """Deseasonalise (optional) and transform, WITHOUT estimating.

        Single source of truth for how a Model turns ORIGINAL levels into the
        stationary series it estimates on. Identification tools (CCM, Tiao-Box)
        must call this instead of replaying the same steps themselves, so that
        "the series we identify on" and "the series we estimate on" cannot drift
        apart when this pipeline changes.

        The seasonal adjustment is log -> d=1 -> deseasonalization (BUG-0003):
        `levels` comes back deseasonalized in level units, the dummies on the
        Box-Cox scale.

        Returns (w, bc, levels_after_deseason, dummies, deseason_info).
        """
        levels = self.series.data
        dummies = deseason_info = None
        # BUG-0003: log -> d=1 -> deseasonalization, as art. The dummies are on
        # the Box-Cox scale; `levels` comes back deseasonalized in level units.
        if self.deseason:
            from .deseason import deseasonalize
            yr, sub = self.series.start
            levels, dummies, deseason_info = deseasonalize(
                levels, self.lam, s=self.series.freq, start_sub=sub,
                mode=self.deseason, window=self.estwin)
        w, bc = transform.transform(levels, lam=self.lam, d=self.d, D=self.D,
                                    s=self.series.freq,
                                    scale=self.scale if scale is None else scale)
        # Guard here, in the single source of truth, not in each caller. A
        # Box-Cox with lam=0 on a series that touches zero or goes negative
        # yields NaN, the engine then returns ifault=0 with a NaN Sigma, and
        # every downstream number is NaN while the fit reports itself healthy.
        # Silently propagating that is the worst outcome available.
        if not np.all(np.isfinite(w)):
            bad = [self.series.names[j] for j in range(w.shape[1])
                   if not np.all(np.isfinite(w[:, j]))]
            raise ValueError(
                f"the transformed series is not finite for {bad} (lam={self.lam}): "
                "lam=0 is a log and needs strictly positive data. Use lam=1, or "
                "check the levels. (Refusing to return NaN silently.)")
        return w, bc, levels, dummies, deseason_info

    def fit(self):
        """Deseasonalise (optional), transform and estimate by exact ML (C engine)."""
        from ._engine import estimate_w
        w, bc, levels, dummies, dsinfo = self.prepare()
        if self.deseason:
            self._dummies, self._deseason_info = dummies, dsinfo
        self._levels = levels
        self._w, self._bc = w, bc
        self.result = estimate_w(
            w, p=self.p, q=self.q, include_mean=self.include_mean,
            diag_ar=self.diag_ar, diag_ma=self.diag_ma, diag_cov=self.diag_cov,
            method=self.method, twostep=self.twostep, hessian=self.hessian,
            estwin=self.estwin_eff or 0,
        )
        self.se_method = self.result.pop("se_method", "bfgs")
        if (self.hessian == "fd" and self.result.get("npar")
                and self.se_method == "bfgs"):
            # The pure-Python estimator: fdhess here, the port of the C's.
            from .stderr import legacy_fd_std_errors
            cov, std, how, info = legacy_fd_std_errors(
                self.result, w[:self.result["residuals"].shape[0]], self.p, self.q, self.include_mean, self.diag_ar,
                self.diag_ma, self.diag_cov, self.method)
            self.result["cov"], self.result["std_errors"] = cov, std
            self.result["se_info"] = info
            self.se_method = how
        return self

    def forecast(self, L, b=0, bands=False):
        """Forecast L steps ahead (origin = last obs minus b).

        Returns levels (L, m), or (levels, low95, high95) if bands=True.
        """
        if self.result is None:
            raise RuntimeError("call fit() before forecast()")
        from .forecast import forecast_levels, forecast_level_variances
        lev_des, _ = forecast_levels(self.result, self._w, self._bc,
                                     lam=self.lam, scale=self.scale, d=self.d,
                                     D=self.D, s=self.series.freq, L=L, b=b)
        from .deseason import seasonal_path, reseasonalize
        m = self.series.m
        freq = self.series.freq
        sub = self.series.start[1]
        origin = self.series.nobs - b
        dseas = np.zeros((L, m))                  # on the Box-Cox scale
        if self.deseason and self._dummies is not None:
            dseas = seasonal_path(self._dummies, origin, L, sub, freq)
        levels = reseasonalize(lev_des, dseas, self.lam)
        if not bands:
            return levels
        v_level, _, _ = forecast_level_variances(
            self.result["phi"], self.result["theta"], self.result["sigma"],
            L, self.d, self.D, freq)
        low = np.zeros((L, m)); high = np.zeros((L, m))
        for l in range(1, L + 1):
            for i in range(m):
                sd = np.sqrt(v_level[l, i, i])
                cf = self.scale * transform.boxcox_fwd(lev_des[l - 1, i], self.lam)
                low[l - 1, i] = transform.boxcox_inv(
                    (cf - 1.96 * sd) / self.scale + dseas[l - 1, i], self.lam)
                high[l - 1, i] = transform.boxcox_inv(
                    (cf + 1.96 * sd) / self.scale + dseas[l - 1, i], self.lam)
        return levels, low, high

    def _recursive_from_fit(self, H):
        """The C's -estwin writer on THIS fit (BUG-0034): the window's
        parameters, the window's residuals (zero past it), and from every
        origin e in [estwin_eff, nobs_eff] H steps with the data up to e,
        re-seasonalized on the Box-Cox scale."""
        from .forecast import forecast_w
        from .deseason import reseasonalize
        w, bc = self._w, self._bc
        nobs_eff, m = w.shape
        freq, sub = self.series.freq, self.series.start[1]
        off = self.d + self.D * freq
        res = self.result
        a = np.zeros_like(w)
        a[:res["residuals"].shape[0]] = res["residuals"]
        rows = []
        for e in range(self.estwin_eff, nobs_eff + 1):
            b = nobs_eff - e
            rraw = e + off
            wf = forecast_w(res["phi"], res["theta"], res["mu"], w, a, H, b=b)
            lvl = transform.integrate_forecast(bc[:rraw], wf, lam=self.lam,
                                               scale=self.scale, d=self.d,
                                               D=self.D, s=freq)
            for l in range(1, H + 1):
                for j in range(m):
                    v = lvl[l - 1, j]
                    if self.deseason and self._dummies is not None:
                        period = (rraw + l + sub - 2) % freq
                        v = float(reseasonalize(v, self._dummies[j][period], self.lam))
                    rows.append((rraw, j, l, float(v)))
        return rows

    def recursive_forecast(self, estwin, H):
        """Fixed-parameter recursive forecasts from multiple origins (-estwin).

        Estimates once on the first `estwin` raw observations; returns a list of
        (origin_raw_index, series_idx, horizon, level). Supports general VARMA(p,q).
        """
        if (self.result is not None and self.estwin == estwin
                and self.estwin_eff is not None):
            return self._recursive_from_fit(H)
        from .forecast import recursive_forecast
        rows, _ = recursive_forecast(
            self.series, estwin, H, lam=self.lam, d=self.d, D=self.D,
            scale=self.scale, p=self.p, q=self.q, include_mean=self.include_mean,
            diag_ar=self.diag_ar, diag_ma=self.diag_ma, diag_cov=self.diag_cov,
            deseason=self.deseason)
        return rows

    def irf(self, horizon, orthogonalized=True):
        """Orthogonalised impulse responses OIRF[0..horizon] (shape (H+1, m, m))."""
        if self.result is None:
            raise RuntimeError("call fit() before irf()")
        from .irf import oirf, psi_weights
        if orthogonalized:
            return oirf(self.result["phi"], self.result["theta"],
                        self.result["sigma"], horizon)
        return psi_weights(self.result["phi"], self.result["theta"], horizon)

    def fevd(self, horizon):
        """Forecast-error variance decomposition (percentages), shape (H, m, m)."""
        if self.result is None:
            raise RuntimeError("call fit() before fevd()")
        from .irf import fevd
        return fevd(self.result["phi"], self.result["theta"],
                    self.result["sigma"], horizon)

    def n_arma(self):
        """The ARMA coefficients estimated: m per lag under a diagonal
        restriction, m^2 otherwise. Hosking's Q subtracts them (BUG-0015)."""
        m = self.series.data.shape[1]
        return (self.p * (m if self.diag_ar else m * m)
                + self.q * (m if self.diag_ma else m * m))

    def diagnostics(self, lag=None):
        """Multivariate residual diagnostics: Hosking Q and Jarque-Bera.

        `lag` defaults to freq + 2 (14 for monthly), matching the C engine.
        """
        if self.result is None:
            raise RuntimeError("call fit() before diagnostics()")
        from .diagnostics import hosking_q, jarque_bera_mv
        res = self.result["residuals"]
        if lag is None:
            from .diagnostics import hosking_lags
            lag = hosking_lags(self.series.freq, res.shape[0])
        Q, qdf, qp = hosking_q(res, lag, self.n_arma())
        JB, jdf, jp = jarque_bera_mv(res)
        return {"hosking_Q": Q, "hosking_df": qdf, "hosking_p": qp, "hosking_lag": lag,
                "JB": JB, "JB_df": jdf, "JB_p": jp}

    # convenience accessors -------------------------------------------------
    def _get(self, key):
        return None if self.result is None else self.result[key]

    @property
    def params(self):
        return self._get("params")

    @property
    def std_errors(self):
        return self._get("std_errors")

    @property
    def phi(self):
        """AR coefficient matrices, shape (p, m, m)."""
        return self._get("phi")

    @property
    def theta(self):
        """MA coefficient matrices, shape (q, m, m)."""
        return self._get("theta")

    @property
    def mu(self):
        """Mean/drift vector, shape (m,)."""
        return self._get("mu")

    @property
    def sigma(self):
        """Innovation covariance Sigma, shape (m, m)."""
        return self._get("sigma")

    @property
    def sigma2(self):
        return self._get("sigma2")

    @property
    def residuals(self):
        """Estimation residuals, shape (nobs, m)."""
        return self._get("residuals")

    @property
    def loglik(self):
        return self._get("logelf")

    @property
    def ifault(self):
        """MODEL adequacy code (0 OK, 1 Q not PD, 2 AR unit root, 3 non-stationary,
        4 MA non-invertible, 5 numerical). NOT an optimiser convergence flag —
        see `termcode`."""
        return self._get("ifault")

    @property
    def termcode(self):
        """OPTIMIZER termination code (raxopt): 1 gradient <= gradtol, 2 step
        <= steptol (both = converged), 3 line search found no lower point,
        4 iteration limit, 5 five max-length steps. None if the backend does not
        report it. A fit can have ifault == 0 and still not have converged."""
        try:
            return self.result.get("termcode")
        except AttributeError:
            return None

    @property
    def converged(self):
        """True/False from `termcode`; None when the backend does not report it.

        termcode 0 means the optimiser never ran (no free parameters, or the
        initial evaluation failed), so the values are the starting ones — that is
        not convergence either.
        """
        tc = self.termcode
        if tc is None:
            return None
        # A stop with MA inverse roots on the invertibility wall is not a
        # convergence, whatever the termcode (BUG-0010; as the ladder and the C).
        return tc in (1, 2) and not self.ma_boundary

    @property
    def ma_boundary(self):
        """MA inverse roots within 5e-5 of the unit circle at the estimate (the
        engine refuses beyond 1 + 5e-5, so these are on the invertibility
        wall). A fact about the fit, as the C and the ladder report it; what
        it means for the model is the analyst's (or sima's) to study."""
        return self._ma_wall()[0]

    @property
    def ma_nroots(self):
        """How many MA inverse roots the model has (m·q)."""
        return self._ma_wall()[1]

    def _ma_wall(self):
        from .ladder import _ma_boundary
        try:
            th = self.theta
        except Exception:                                  # pragma: no cover
            return 0, 0
        return _ma_boundary(th) if th is not None else (0, 0)

    @property
    def nit(self):
        """Optimiser iteration count, or None if not reported."""
        try:
            return self.result.get("nit")
        except AttributeError:
            return None
