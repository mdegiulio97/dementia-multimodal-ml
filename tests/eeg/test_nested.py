import numpy as np

from dementia_ml.eeg import nested


def test_make_search_grid_logreg():
    s = nested.make_search("logreg", 0)
    assert s.param_grid["selectkbest__k"] == [10, 20, 50, "all"]
    assert s.param_grid["logisticregression__C"] == [0.01, 0.1, 1, 10]


def test_make_search_grid_lgbm():
    s = nested.make_search("lgbm", 0)
    assert s.param_grid["lgbmclassifier__num_leaves"] == [7, 15, 31]
    assert s.param_grid["lgbmclassifier__learning_rate"] == [0.05, 0.1]


def test_search_fits_with_groups_and_caps_k():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 8))
    y = np.repeat([0, 1], 60)
    X[y == 1, 0] += 2
    groups = np.repeat(np.arange(24), 5)
    s = nested.make_search("logreg", 0).fit(X, y, groups=groups)
    assert s.predict_proba(X).shape == (120, 2)


def test_knn_fixed_has_five_neighbours():
    from sklearn.preprocessing import StandardScaler

    m = nested.fixed_model("knn", 0)
    assert m[-1].n_neighbors == 5
    assert isinstance(m[0], StandardScaler)


def test_knn_has_no_search():
    import pytest

    with pytest.raises(ValueError, match="knn has no search"):
        nested.make_search("knn", 0)
