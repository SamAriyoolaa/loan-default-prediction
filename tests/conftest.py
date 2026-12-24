"""Fixtures built from the 400-loan sample in data/sample (the full cohort is not needed for tests)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, data  # noqa: E402

SAMPLE = ROOT / "data" / "sample" / "lending_club_sample_400.csv"


@pytest.fixture
def raw_sample():
    return data.load_raw(SAMPLE)


@pytest.fixture
def loans():
    return data.load_dataset(SAMPLE, sample_rows=None)


def _clean(v):
    if isinstance(v, float) and np.isnan(v):
        return None
    return v.item() if hasattr(v, "item") else v


@pytest.fixture
def one_loan(loans):
    X, _ = loans
    return {k: _clean(v) for k, v in X.iloc[0].to_dict().items()}


@pytest.fixture
def tiny_bundle(loans, tmp_path):
    from sklearn.linear_model import LogisticRegression

    from src.preprocessing import build_pipeline
    from src.train import raw_schema
    from mltoolkit.utils import save_artifact

    X, y = loans
    pipe = build_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)).fit(X, y)
    bundle = {"pipeline": pipe, "threshold": 0.5, "metadata": {"model_name": "test-lr", "schema": raw_schema(X)}}
    path = tmp_path / "model.joblib"
    save_artifact(bundle, path)
    return bundle, path
