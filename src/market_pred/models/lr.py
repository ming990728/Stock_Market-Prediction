from __future__ import annotations

from typing import Dict, List, Tuple, Any, Optional

import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def fit_lr_timeseries_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    C_grid: Optional[List[float]] = None,
    max_iter: int = 5000,
    scoring: str = "roc_auc",
    n_jobs: int = -1,
    verbose: int = 1,
):
    if C_grid is None:
        C_grid = [0.01, 0.1, 1.0, 10.0]

    tscv = TimeSeriesSplit(n_splits=n_splits)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=max_iter, penalty="l2", solver="lbfgs")),
    ])

    param_grid = {"lr__C": C_grid}

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=tscv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=verbose,
        refit=True,   # best_estimator_ refit on full data
    )

    gs.fit(X, y)
    return gs.best_estimator_, gs
