import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config, data
from src.preprocessing import build_pipeline, model_columns


def test_load_raw_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_raw(tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        data.load_raw(bad)


def test_clean_target_and_legacy_zeros(raw_sample):
    df = raw_sample.copy()
    df.loc[df.index[0], "mths_since_last_delinq"] = 0
    out = data.clean(df)
    assert set(out[config.TARGET]) == {0, 1}
    assert out[config.TARGET].sum() == (df["loan_status"] == "Charged Off").sum()
    assert np.isnan(out.loc[0, "mths_since_last_delinq"])     # 2007-08 files used 0 for "none"


def test_clean_rejects_unknown_status_and_bad_income(raw_sample):
    df = raw_sample.copy()
    df.loc[df.index[0], "loan_status"] = "Current"           # not matured: must never reach training
    with pytest.raises(ValueError, match="loan_status"):
        data.clean(df)
    df = raw_sample.copy()
    df.loc[df.index[0], "annual_inc"] = 0
    with pytest.raises(ValueError, match="annual_inc"):
        data.clean(df)


def test_build_cohort_keeps_only_matured_final_outcomes(raw_sample):
    src = raw_sample.copy()
    src["term"] = src["term"].astype(str)                       # raw files store "36" / " 60 months"
    src.loc[src.index[0], ["issue_d", "term", "loan_status"]] = ["2013-01-01", "60", "Fully Paid"]   # matures 2018
    src.loc[src.index[1], "loan_status"] = "Current"
    src.loc[src.index[2], "loan_status"] = "Does not meet the credit policy. Status:Fully Paid"
    src.loc[src.index[3], ["issue_d", "term"]] = ["2012-10-01", " 60 months"]                        # matures 2017-10
    out = data.build_cohort([src])
    assert len(out) == len(src) - 3
    assert set(out["loan_status"]) <= {"Fully Paid", "Charged Off"}


def test_load_dataset_sampling_is_stratified(loans):
    X, y = data.load_dataset(data.config.ROOT / "data/sample/lending_club_sample_400.csv", sample_rows=200)
    _, y_all = loans
    assert len(X) == 200 and abs(y.mean() - y_all.mean()) < 0.01
    assert list(X.columns) == config.RAW_FEATURES


def test_pipeline_output_complete_and_numeric(loans):
    X, y = loans
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    Z = pipe[:-1].transform(X)
    assert not Z.isna().any().any() and Z.columns.is_unique
    numeric, categorical = model_columns()
    assert set(numeric) <= set(Z.columns)
    assert not any(c in Z.columns for c in categorical)        # all one-hot encoded


def test_pipeline_handles_unseen_categories_and_missing_values(loans):
    X, y = loans
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    new = X.head(3).copy()
    new["addr_state"] = "ZZ"
    new["purpose"] = "spaceship"
    new.loc[new.index[0], ["revol_util", "mort_acc", "emp_length", "annual_inc"]] = [np.nan, np.nan, np.nan, np.nan]
    p = pipe.predict_proba(new)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_scaler_statistics_come_from_training_rows_only(loans):
    X, y = loans
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X.iloc[:200], y.iloc[:200])
    scaler = pipe.named_steps["encode"].named_transformers_["num"].named_steps["scale"]
    clipped = pipe.named_steps["clip"].transform(pipe.named_steps["features"].transform(X.iloc[:200]))
    numeric, _ = model_columns()
    med = clipped[numeric].median()
    assert np.allclose(scaler.mean_, clipped[numeric].fillna(med).mean(), rtol=1e-6, atol=1e-9)
