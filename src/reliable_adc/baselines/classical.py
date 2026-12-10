"""Feature-based baselines: LightGBM on Wu et al. features, logistic regression for audits."""

from __future__ import annotations

import inspect
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ModelName = Literal["lgbm", "logreg"]


def _full_proba(model_classes: np.ndarray, proba: np.ndarray, n_classes: int) -> np.ndarray:
    """Expand probabilities to all ``n_classes`` columns (absent classes get 0)."""
    out = np.zeros((len(proba), n_classes))
    out[:, model_classes.astype(int)] = proba
    return out


def fit_predict(
    model: ModelName,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    n_classes: int,
    seed: int = 0,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit on train (early-stopping on val where supported); return val and test proba."""
    if model == "lgbm":
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            n_estimators=3000,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        # LightGBM >= 4.7 renamed eval_set to eval_X / eval_y.
        if "eval_X" in inspect.signature(clf.fit).parameters:
            eval_kwargs: dict[str, Any] = {"eval_X": (x_val,), "eval_y": (y_val,)}
        else:
            eval_kwargs = {"eval_set": [(x_val, y_val)]}
        clf.fit(
            x_train,
            y_train,
            callbacks=[lgb.early_stopping(100, verbose=False)],
            **eval_kwargs,
        )
        info: dict[str, Any] = {"best_iteration": int(clf.best_iteration_ or clf.n_estimators)}
        classes = clf.classes_
    elif model == "logreg":
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        )
        clf.fit(x_train, y_train)
        info = {}
        classes = clf.classes_
    else:
        raise ValueError(f"unknown model {model!r}")
    val = _full_proba(classes, np.asarray(clf.predict_proba(x_val)), n_classes)
    test = _full_proba(classes, np.asarray(clf.predict_proba(x_test)), n_classes)
    return val, test, info
