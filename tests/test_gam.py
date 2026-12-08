"""
The numpy GAM must reproduce pygam's ``LinearGAM().gridsearch()`` results.
"""

import numpy as np
import pytest

from tempo_eval import gam

pygam = pytest.importorskip('pygam')


def _fit_both(x, y):
    X = x[:, None]
    ours = gam.LinearGAM().gridsearch(X, y, progress=False)
    theirs = pygam.LinearGAM().gridsearch(X, y, progress=False)
    grid = ours.generate_X_grid(term=0, n=100)
    np.testing.assert_allclose(grid, theirs.generate_X_grid(term=0, n=100), rtol=1e-12)
    return ours, theirs, grid


def _assert_equivalent(x, y, rtol=1e-6, atol=1e-9):
    ours, theirs, grid = _fit_both(x, y)
    assert ours.lam == pytest.approx(np.ravel(theirs.lam)[0])
    np.testing.assert_allclose(ours.predict(grid), theirs.predict(grid), rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        ours.confidence_intervals(grid), theirs.confidence_intervals(grid), rtol=rtol, atol=atol
    )


@pytest.mark.parametrize('seed', range(10))
@pytest.mark.parametrize('n', [30, 100, 1000])
def test_random_data(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.uniform(40, 250, n)
    y = (rng.uniform(size=n) < 0.5 + 0.4 * np.sin(x / 30)).astype(float)
    _assert_equivalent(x, y)


@pytest.mark.parametrize('seed', range(5))
def test_continuous_target(seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(50, 200, 300))
    y = np.abs(rng.normal(0, 0.1, 300)) + (x > 120) * 0.3
    _assert_equivalent(x, y)


@pytest.mark.parametrize('n', [5, 15, 21, 25])
def test_few_samples(n):
    # fewer samples than coefficients: truncated SVD as in pygam
    rng = np.random.default_rng(n)
    x = rng.uniform(60, 180, n)
    y = rng.uniform(size=n)
    ours, theirs, grid = _fit_both(x, y)
    np.testing.assert_allclose(ours.predict(grid), theirs.predict(grid), rtol=1e-5, atol=1e-8)


def test_ties_in_x():
    x = np.repeat([80.0, 100.0, 120.0, 140.0], 25)
    y = np.tile(np.linspace(0, 1, 25), 4)
    _assert_equivalent(x, y)


def test_backend_switch(monkeypatch):
    assert gam.linear_gam_class() is gam.LinearGAM
    monkeypatch.setenv(gam.GAM_BACKEND_ENV, 'pygam')
    assert gam.linear_gam_class() is pygam.LinearGAM
