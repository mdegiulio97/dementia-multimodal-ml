import numpy as np

from dementia_ml.eval import bootstrap, metrics


def test_calibration_perfect():
    p = np.linspace(0.05, 0.95, 2000)
    y = (np.random.default_rng(0).random(2000) < p).astype(int)
    a, b = metrics.calibration_intercept_slope(y, p)
    assert abs(a) < 0.15 and abs(b - 1) < 0.15


def test_calibration_overconfident_slope_below_one():
    p = np.linspace(0.05, 0.95, 2000)
    y = (np.random.default_rng(0).random(2000) < p).astype(int)
    logit = np.log(p / (1 - p))
    over = 1 / (1 + np.exp(-3 * logit))
    assert metrics.calibration_intercept_slope(y, over)[1] < 0.5


def test_brier_multiclass_perfect_is_zero():
    assert metrics.brier(np.array([0, 2]), np.array([[1, 0, 0], [0, 0, 1.0]])) == 0


def test_brier_binary():
    assert metrics.brier(np.array([1, 0]), np.array([0.5, 0.5])) == 0.25


def test_paired_ci_skips_undefined():
    def fn(i):
        return (1.0, 0.5) if len(set(i % 2)) > 1 else (np.nan, 0.5)

    out = bootstrap.paired_ci(fn, n=10, n_boot=50)
    assert out["inflation"]["estimate"] == 0.5
    assert out["leaky"]["estimate"] == 1.0 and out["safe"]["estimate"] == 0.5
