import numpy as np
import pytest

from dementia_ml.eval import bootstrap


def test_independent_diff_ci_known_means():
    a, b = np.ones(30), np.zeros(40)
    out = bootstrap.independent_diff_ci(
        lambda i: a[i].mean(), 30, lambda i: b[i].mean(), 40, n_boot=100
    )
    assert out["difference"]["estimate"] == 1.0
    assert out["difference"]["ci_low"] == out["difference"]["ci_high"] == 1.0
    assert set(out) == {"a", "b", "difference", "n_boot_valid"}


def test_independent_diff_ci_skips_undefined():
    b = np.arange(40.0)

    def fn_b(i):
        if b[i].mean() < np.median(b):
            raise ValueError("undefined")
        return b[i].mean()

    out = bootstrap.independent_diff_ci(lambda i: 1.0, 30, fn_b, 40, n_boot=200)
    assert 0 < out["n_boot_valid"] < 200


def test_independent_diff_ci_all_undefined_raises():
    def bad(i):
        raise ValueError("undefined")

    with pytest.raises(ValueError):
        bootstrap.independent_diff_ci(lambda i: 1.0, 5, bad, 5, n_boot=10)
