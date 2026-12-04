"""Model search fixed by the analysis plan (section 4).

StandardScaler -> SelectKBest(ANOVA F) -> classifier, with hyperparameters chosen by an
inner cross-validation grouped by recording or participant. Pass ``groups`` to ``fit``.
"""

from typing import Literal

from lightgbm import LGBMClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dementia_ml.eeg import classify

Model = Literal["logreg", "lgbm", "knn"]
KNN_K = 5  # analysis plan v2, section 4: fixed, never searched
K_GRID = [10, 20, 50, "all"]
GRIDS = {
    "logreg": {"logisticregression__C": [0.01, 0.1, 1, 10]},
    "lgbm": {
        "lgbmclassifier__num_leaves": [7, 15, 31],
        "lgbmclassifier__learning_rate": [0.05, 0.1],
    },
}


def _classifier(model: Model, seed: int):
    if model == "logreg":
        return LogisticRegression(max_iter=5000)
    if model == "lgbm":
        return LGBMClassifier(
            n_estimators=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            random_state=seed, verbose=-1,
        )  # fmt: skip
    raise ValueError(model)


def make_search(model: Model, seed: int = 0, n_jobs: int = 8) -> GridSearchCV:
    if model == "knn":
        raise ValueError("knn has no search (analysis plan v2, section 4)")
    pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif), _classifier(model, seed))
    return GridSearchCV(
        pipe,
        {"selectkbest__k": K_GRID, **GRIDS[model]},
        scoring="roc_auc_ovr",
        cv=GroupKFold(n_splits=5),
        n_jobs=n_jobs,
        refit=True,
    )


def fixed_model(model: Model, seed: int = 0):
    """The package's fixed-hyperparameter models (sensitivity analysis) and k-NN."""
    if model == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=KNN_K))
    return classify._model(model, seed)
