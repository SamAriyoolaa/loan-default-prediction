"""Candidate models and their documented search spaces.

Class imbalance (13.6% defaults) is handled with class weights rather than resampling: weights keep
the real data, cost nothing at prediction time, and on 80,000 rows SMOTE would only add synthetic
noise. The decision threshold is tuned separately (src/train.py), so weights mainly help the
optimiser pay attention to defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from . import config
from .preprocessing import build_pipeline, transformed_feature_names

# negatives / positives in the matured cohort (165,053 / 26,012)
SCALE_POS_WEIGHT = 6.35


@dataclass
class ModelSpec:
    name: str
    factory: Callable
    param_grid: dict = field(default_factory=dict)
    search: str = "grid"
    n_iter: int = 10
    imbalance: str = "class weights"

    def build(self):
        return self.factory()


def _lr():
    return build_pipeline(LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=2000,
                                             random_state=config.RANDOM_STATE))


def _rf():
    return build_pipeline(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                 max_samples=0.5, n_jobs=config.N_JOBS,
                                                 random_state=config.RANDOM_STATE))


def _xgb():
    return build_pipeline(XGBClassifier(n_estimators=600, learning_rate=0.05, tree_method="hist",
                                        scale_pos_weight=SCALE_POS_WEIGHT, eval_metric="aucpr",
                                        n_jobs=config.N_JOBS, random_state=config.RANDOM_STATE, verbosity=0))


LR_GRID = {"model__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0], "model__l1_ratio": [0.0, 1.0]}  # 0 = L2, 1 = L1
RF_GRID = {
    "model__max_depth": [10, 16, None],
    "model__min_samples_leaf": randint(10, 80),
    "model__max_features": ["sqrt", 0.2, 0.35],
}
XGB_GRID = {
    "model__max_depth": randint(2, 6),
    "model__learning_rate": loguniform(0.01, 0.1),
    "model__n_estimators": randint(200, 900),
    "model__min_child_weight": randint(1, 30),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.4, 0.5),
    "model__reg_lambda": loguniform(0.5, 20),
}


def _stacking(fitted: dict):
    """Stack the *tuned* base pipelines; a logistic regression combines their out-of-fold probabilities."""
    def factory():
        estimators = [(k, clone(fitted[n])) for k, n in
                      [("lr", "Logistic Regression"), ("rf", "Random Forest"), ("xgb", "XGBoost")]]
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000),
            cv=StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_STATE),
            stack_method="predict_proba", n_jobs=1)
    return factory


def get_model_specs(fitted: dict | None = None) -> list[ModelSpec]:
    """Base models first; the stack is built lazily from the tuned bases once they exist in ``fitted``."""
    specs = [
        ModelSpec("Logistic Regression", _lr, LR_GRID),
        ModelSpec("Random Forest", _rf, RF_GRID, search="random", n_iter=8),
        ModelSpec("XGBoost", _xgb, XGB_GRID, search="random", n_iter=12),
    ]
    if fitted is not None:
        specs.append(_LazyStack(fitted))
    return specs


class _LazyStack(ModelSpec):
    def __init__(self, fitted):
        super().__init__("Stacking (LR + RF + XGBoost)", lambda: _stacking(fitted)(), {},
                         imbalance="class weights (bases)")


COMPLEXITY = {"Logistic Regression": 0, "XGBoost": 1, "Random Forest": 2, "Stacking (LR + RF + XGBoost)": 3}


def complexity_rank(name: str) -> int:
    return COMPLEXITY.get(name, 99)


def native_importance(pipeline) -> pd.Series | None:
    model = pipeline.named_steps["model"] if hasattr(pipeline, "named_steps") else pipeline
    if isinstance(model, StackingClassifier):
        return None
    names = transformed_feature_names(pipeline)
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
    if hasattr(model, "coef_"):
        return pd.Series(np.abs(model.coef_[0]), index=names).sort_values(ascending=False)
    return None


def linear_coefficients(pipeline) -> pd.Series:
    """Signed standardised coefficients (log-odds per 1 SD) of the logistic regression."""
    model = pipeline.named_steps["model"]
    s = pd.Series(model.coef_[0], index=transformed_feature_names(pipeline))
    return s.reindex(s.abs().sort_values(ascending=False).index)
