"""
Generalized additive models (GAMs) for the "estimated metric for tempo" figures.

tempo_eval historically used :py:class:`pygam.LinearGAM` as
``LinearGAM().gridsearch(X, y)``: one penalized B-spline term (20 splines, order 3,
second derivative penalty) plus intercept, normal distribution with identity link,
smoothing parameter chosen by GCV from ``np.logspace(-3, 3, 11)``.

This module re-implements exactly that model with plain numpy (and :py:mod:`scipy.stats`
for t-quantiles). The linear algebra (QR, SVD with pygam's truncation, Cholesky with
diagonal loading fallback), the statistics (effective degrees of freedom, scale, GCV with
``gamma=1.4``, covariance) and the grid search tie-breaking follow pygam 0.12, so results
agree with pygam up to floating point rounding (verified by ``tests/test_gam.py`` and the
golden report tests). pygam's general machinery (sparse matrices, iterative PIRLS for
non-normal distributions, input validation) is not needed for this model, which makes the
re-implementation roughly an order of magnitude faster.

Switching back to pygam
-----------------------
:py:class:`LinearGAM` mimics the subset of the pygam interface used by tempo_eval
(``gridsearch``, ``generate_X_grid``, ``predict``, ``confidence_intervals``).
To use pygam instead, install it (``pip install tempo_eval[pygam]``) and either

- set the environment variable ``TEMPO_EVAL_GAM_BACKEND=pygam``, or
- replace the body of :py:func:`linear_gam_class` with ``from pygam import LinearGAM``.

The spline basis is adapted from pygam (``pygam.utils.b_spline_basis``),
Copyright (c) 2017 Daniel Servén Marín, Charlie Brummitt, Apache License 2.0,
https://github.com/dswah/pyGAM.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import scipy.stats

logger = logging.getLogger('tempo_eval')

GAM_BACKEND_ENV = 'TEMPO_EVAL_GAM_BACKEND'

EPS = np.finfo(np.float64).eps  # machine epsilon, as in pygam
N_SPLINES = 20  # pygam default
SPLINE_ORDER = 3  # pygam default
LAM_GRID = np.logspace(-3, 3, 11)  # pygam's default grid for gridsearch
GCV_GAMMA = 1.4  # pygam default weighting of the effective degrees of freedom in GCV
CONSTRAINT_L2 = 1e-3  # pygam's initial diagonal loading (only used if Cholesky fails)
CONSTRAINT_L2_MAX = 1e-1  # pygam's maximum diagonal loading
T_PPF_LIMIT = 1e100  # see _t_ppf


def linear_gam_class() -> type:
    """
    Class used to fit GAMs: :py:class:`LinearGAM` from this module or,
    if ``TEMPO_EVAL_GAM_BACKEND=pygam``, :py:class:`pygam.LinearGAM`.
    """
    if os.environ.get(GAM_BACKEND_ENV, 'numpy').lower() == 'pygam':
        from pygam import LinearGAM as PyGamLinearGAM

        return PyGamLinearGAM
    return LinearGAM


def b_spline_basis(
    x: np.ndarray, edge_knots: np.ndarray, n_splines: int = N_SPLINES, spline_order: int = SPLINE_ORDER
) -> np.ndarray:
    """
    Non-periodic B-spline basis with linear extrapolation outside the edge knots
    (dense version of ``pygam.utils.b_spline_basis``).

    :param x: 1-D data
    :param edge_knots: minimum and maximum of the training data
    :param n_splines: number of splines
    :param spline_order: order of the splines
    :return: array of shape ``(len(x), n_splines)``
    """
    edge_knots = np.sort(edge_knots)
    offset = edge_knots[0]
    scale = edge_knots[-1] - edge_knots[0]
    if scale == 0:
        scale = 1

    boundary_knots = np.linspace(0, 1, 1 + n_splines - spline_order)
    diff = np.diff(boundary_knots[:2])[0]

    # scale data and append the edges, which force symmetric bases at 0 and 1
    x = (np.ravel(x) - offset) / scale
    x = np.r_[x, 0.0, 1.0]
    x_extrapolate_l = x < 0
    x_extrapolate_r = x > 1
    x_interpolate = ~(x_extrapolate_r + x_extrapolate_l)
    x = np.atleast_2d(x).T

    aug = np.arange(1, spline_order + 1) * diff
    aug_knots = np.r_[-aug[::-1], boundary_knots, 1 + aug]
    aug_knots[-1] += 1e-9  # want last knot inclusive

    # prepare Haar basis
    bases = (x >= aug_knots[:-1]).astype(int) * (x < aug_knots[1:]).astype(int)
    bases[-1] = bases[-2][::-1]  # force symmetric bases at 0 and 1

    # do recursion from Hastie et al. vectorized
    maxi = len(aug_knots) - 1
    prev_bases = None
    for m in range(2, spline_order + 2):
        maxi -= 1
        num = (x - aug_knots[:maxi]) * bases[:, :maxi]
        left = num / (aug_knots[m - 1 : maxi + m - 1] - aug_knots[:maxi])
        num = (aug_knots[m : maxi + m] - x) * bases[:, 1 : maxi + 1]
        right = num / (aug_knots[m : maxi + m] - aug_knots[1 : maxi + 1])
        prev_bases = bases[-2:]
        bases = left + right

    # linear extrapolation
    if (any(x_extrapolate_r) or any(x_extrapolate_l)) and spline_order > 0:
        bases[~x_interpolate] = 0.0
        left = prev_bases[:, :-1] / (aug_knots[spline_order:-1] - aug_knots[: -spline_order - 1])
        right = prev_bases[:, 1:] / (aug_knots[spline_order + 1 :] - aug_knots[1:-spline_order])
        grads = spline_order * (left - right)
        if any(x_extrapolate_l):
            bases[x_extrapolate_l] = grads[0] * x[x_extrapolate_l] + bases[-2]
        if any(x_extrapolate_r):
            bases[x_extrapolate_r] = grads[1] * (x[x_extrapolate_r] - 1) + bases[-1]

    # remove the extra data points
    return bases[:-2]


def _second_derivative_penalty(n: int) -> np.ndarray:
    """``D^T D`` for the second order difference matrix ``D`` (``pygam.penalties.derivative``)."""
    if n == 1:
        return np.zeros((1, 1))
    d = np.diff(np.eye(n), n=2, axis=0)  # rows: second differences
    # pygam computes D.dot(D.T) with D = diff of the identity along the last axis, i.e. D^T here
    return d.T @ d


class NotPositiveDefiniteError(ValueError):
    """Raised if the penalty matrix cannot be factorized."""


def _cholesky(a: np.ndarray) -> np.ndarray:
    """Upper triangular Cholesky factor with pygam's diagonal loading fallback."""
    diag = np.eye(a.shape[0])
    constraint_l2 = CONSTRAINT_L2
    while constraint_l2 <= CONSTRAINT_L2_MAX:
        try:
            return np.linalg.cholesky(a).T
        except np.linalg.LinAlgError:
            # replicates pygam: the loading is only added after the first failure
            a = a - constraint_l2 * diag
            constraint_l2 *= 10
            a = a + constraint_l2 * diag
    raise NotPositiveDefiniteError('Matrix is not positive definite.')


def _prepare(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Validated data, edge knots, model matrix and its QR decomposition."""
    x = np.asarray(X, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('X and y must be finite.')
    edge_knots = np.r_[np.min(x), np.max(x)]
    splines = b_spline_basis(x, edge_knots)
    modelmat = np.hstack([splines, np.ones((splines.shape[0], 1))])
    q, r = np.linalg.qr(modelmat)
    if not (np.isfinite(q).all() and np.isfinite(r).all()):
        raise ValueError('QR decomposition produced NaN or Inf. Check X data.')
    return x, y, edge_knots, modelmat, q, r


class LinearGAM:
    """
    Linear GAM ``s(0) + intercept`` with normal distribution and identity link.

    Drop-in replacement for the subset of :py:class:`pygam.LinearGAM` used by tempo_eval.
    """

    def __init__(self, lam: float = 0.6) -> None:
        self.lam = lam
        self.coef_: np.ndarray | None = None
        self.edge_knots_: np.ndarray | None = None
        self.statistics_: dict = {}

    # ---------------------------------------------------------------- model matrix

    def _modelmat(self, x: np.ndarray) -> np.ndarray:
        splines = b_spline_basis(x, self.edge_knots_)
        return np.hstack([splines, np.ones((splines.shape[0], 1))])

    def _penalty(self) -> np.ndarray:
        m = N_SPLINES + 1
        p = np.zeros((m, m))
        p[:N_SPLINES, :N_SPLINES] = self.lam * _second_derivative_penalty(N_SPLINES)
        return p  # the intercept is not penalized

    # ---------------------------------------------------------------- fitting

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearGAM:
        """
        Fit the model for the current ``lam``.

        For a normal distribution with identity link, pygam's PIRLS iterations reduce to a
        single penalized least squares solve via QR and SVD (Wood 2006, p. 183), which we
        perform with the same truncation of small dimensions as pygam.
        """
        return self._fit(*_prepare(X, y))

    def _fit(
        self, x: np.ndarray, y: np.ndarray, edge_knots: np.ndarray, modelmat: np.ndarray, q: np.ndarray, r: np.ndarray
    ) -> LinearGAM:
        """Fit with precomputed model matrix and its QR decomposition (independent of ``lam``)."""
        self.edge_knots_ = edge_knots
        n, m = modelmat.shape
        e = _cholesky(np.eye(m) * np.sqrt(EPS) + self._penalty())
        min_n_m = min(m, n)
        u, d, vt = np.linalg.svd(np.vstack([r, e]), full_matrices=False)
        u1 = u[:min_n_m, :min_n_m]
        b = (vt[:min_n_m].T * d[:min_n_m] ** -1) @ u1.T @ q.T
        self.coef_ = b @ y

        # model statistics
        mu = modelmat @ self.coef_
        edof = np.diagonal(u1 @ u1.T).sum()
        deviance = np.sum((y - mu) ** 2)
        scale = (deviance / (n - edof)) ** 0.5
        self.statistics_ = {
            'n_samples': n,
            'edof': edof,
            'scale': scale,
            'cov': (b @ b.T) * scale**2,
            'GCV': (n * deviance) / (n - GCV_GAMMA * edof) ** 2,
        }
        return self

    def gridsearch(self, X: np.ndarray, y: np.ndarray, progress: bool = False) -> LinearGAM:
        """
        Fit models for all ``lam`` in ``np.logspace(-3, 3, 11)`` and keep the one with the
        lowest GCV score (the first one, in case of ties; models that fail are skipped).

        :param X: data of shape ``(n, 1)``
        :param y: target values
        :param progress: ignored (pygam compatibility)
        :return: self, fitted with the best ``lam``
        """
        prepared = _prepare(X, y)
        best, best_score = None, np.inf
        for lam in LAM_GRID:
            try:
                gam = LinearGAM(lam=lam)._fit(*prepared)
            except ValueError as e:
                logger.debug(f'GAM fit failed for lam={lam}: {e}')
                continue
            if gam.statistics_['GCV'] < best_score:
                best, best_score = gam, gam.statistics_['GCV']
        if best is None:
            raise ValueError('No GAM could be fitted.')
        self.__dict__.update(best.__dict__)
        return self

    # ---------------------------------------------------------------- prediction

    def generate_X_grid(self, term: int = 0, n: int = 100) -> np.ndarray:
        """Evenly spaced grid of ``n`` values between the edge knots, shape ``(n, 1)``."""
        return np.linspace(self.edge_knots_[0], self.edge_knots_[1], num=n)[:, None]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted values."""
        return self._modelmat(np.asarray(X, dtype=np.float64)) @ self.coef_

    def confidence_intervals(self, X: np.ndarray, width: float = 0.95) -> np.ndarray:
        """Confidence intervals of the prediction, shape ``(n, 2)``."""
        modelmat = self._modelmat(np.asarray(X, dtype=np.float64))
        lp = modelmat @ self.coef_
        var = ((modelmat @ self.statistics_['cov']) * modelmat).sum(axis=1)
        alpha = (1 - width) / 2.0
        df = self.statistics_['n_samples'] - self.statistics_['edof']
        return np.vstack([lp + _t_ppf(q, df) * var**0.5 for q in (alpha, 1 - alpha)]).T


def _t_ppf(quantile: float, df: float) -> float:
    """
    Quantile of Student's t-distribution, limited to ``±1e100``.

    For (nearly) degenerate fits with very few samples, ``df`` is close to zero and the
    quantile is astronomically large. scipy < 1.17 (used by tempo_eval <= 0.1.2 via pygam)
    limits the result to ``±1e100``, newer versions do not. We apply the limit explicitly,
    so that reports do not depend on the scipy version (the values are meaningless anyway).
    """
    return float(np.clip(scipy.stats.t.ppf(quantile, df=df), -T_PPF_LIMIT, T_PPF_LIMIT))
