"""The single preprocessing + model Pipeline used for training, cross-validation and prediction."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, REPLACED, LoanFeatureEngineer, QuantileClipper
from mltoolkit.utils import onehot_name_combiner


def model_columns() -> tuple[list[str], list[str]]:
    """Numeric and categorical columns that reach the encoder (after engineering and drops)."""
    drop = set(config.DROP_FEATURES) | set(REPLACED)
    numeric = [c for c in config.NUMERIC_FEATURES + ENGINEERED_NUMERIC if c not in drop]
    categorical = [c for c in config.CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL if c not in drop]
    return numeric, categorical


def build_encoder() -> ColumnTransformer:
    numeric, categorical = model_columns()
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=config.RARE_CATEGORY_MIN,
                                 sparse_output=False, feature_name_combiner=onehot_name_combiner)),
    ])
    ct = ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)], remainder="drop",
                           verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def build_pipeline(model) -> Pipeline:
    """features -> outlier clipping -> impute/scale/one-hot -> model. Every step is fitted on training data only."""
    return Pipeline([
        ("features", LoanFeatureEngineer(drop=config.DROP_FEATURES)),
        ("clip", QuantileClipper(quantiles=config.WINSOR_QUANTILES)),
        ("encode", build_encoder()),
        ("model", model),
    ])


def transformed_feature_names(fitted_pipeline) -> list[str]:
    return list(fitted_pipeline.named_steps["encode"].get_feature_names_out())
