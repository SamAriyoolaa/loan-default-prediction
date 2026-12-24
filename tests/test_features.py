import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import (SUB_GRADE_RANK, LoanFeatureEngineer, QuantileClipper, amortized_payment, emp_years)


def base_loan(**overrides):
    row = {
        "loan_amnt": 12000, "term": 36, "int_rate": 0.12, "installment": 398.57, "annual_inc": 60000,
        "dti": 15.0, "delinq_2yrs": 0, "inq_last_6mths": 1, "mths_since_last_delinq": np.nan,
        "mths_since_last_record": np.nan, "open_acc": 8, "pub_rec": 0, "revol_bal": 9000, "revol_util": 0.45,
        "total_acc": 20, "mort_acc": 1, "pub_rec_bankruptcies": 0, "sub_grade": "B3", "emp_length": "4 years",
        "home_ownership": "RENT", "verification_status": "Verified", "purpose": "debt_consolidation",
        "addr_state": "CA", "initial_list_status": "f", "issue_d": "2013-06-01", "earliest_cr_line": "2003-06-01",
        "emp_title": "teacher",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def engineer(df, drop=None):
    return LoanFeatureEngineer(drop=drop).fit(df).transform(df)


def test_affordability_ratios():
    out = engineer(base_loan()).iloc[0]
    assert out["loan_to_income"] == pytest.approx(0.2)
    assert out["payment_to_income"] == pytest.approx(12 * 398.57 / 60000)
    assert out["dti_with_loan"] == pytest.approx(15.0 + 100 * 12 * 398.57 / 60000)
    assert out["revol_bal_to_income"] == pytest.approx(0.15)
    assert out["log_annual_inc"] == pytest.approx(np.log(60000))


def test_installment_derived_when_absent():
    # standard amortisation reproduces LendingClub's instalment to the cent
    assert amortized_payment(12000, 0.12, 36) == pytest.approx(398.57, abs=0.01)
    df = base_loan().drop(columns=["installment"])
    assert engineer(df).iloc[0]["payment_to_income"] == pytest.approx(12 * 398.57 / 60000, rel=1e-4)


def test_credit_history_and_employment():
    out = engineer(base_loan()).iloc[0]
    assert out["credit_history_years"] == pytest.approx(10.0, abs=0.01)
    assert out["emp_length_years"] == 4 and out["emp_tenure_bin"] == "4-6y"
    assert out["emp_title_provided"] == 1
    assert [emp_years(v) for v in ["< 1 year", "1 year", "10+ years", None]][:3] == [0, 1, 10]
    unknown = engineer(base_loan(emp_length=np.nan, emp_title=" ")).iloc[0]
    assert unknown["emp_tenure_bin"] == "unknown" and unknown["emp_title_provided"] == 0


@pytest.mark.parametrize("label,expected", [("< 1 year", "<1y"), ("2 years", "1-3y"), ("6 years", "4-6y"),
                                            ("9 years", "7-9y"), ("10+ years", "10y+")])
def test_tenure_bins(label, expected):
    assert engineer(base_loan(emp_length=label)).iloc[0]["emp_tenure_bin"] == expected


def test_sub_grade_rank_and_delinquency_flags():
    assert SUB_GRADE_RANK["A1"] == 1 and SUB_GRADE_RANK["G5"] == 35
    clean = engineer(base_loan()).iloc[0]
    assert clean["sub_grade_rank"] == SUB_GRADE_RANK["B3"]
    assert clean["ever_delinquent"] == 0 and clean["months_since_delinq"] == config.DELINQ_NEVER_MONTHS
    late = engineer(base_loan(mths_since_last_delinq=14, pub_rec=1)).iloc[0]
    assert late["ever_delinquent"] == 1 and late["months_since_delinq"] == 14
    assert late["has_public_record_history"] == 1


def test_bad_values_become_nan_not_errors():
    out = engineer(base_loan(annual_inc=0, sub_grade="Z9", total_acc=0)).iloc[0]
    assert np.isnan(out["loan_to_income"]) and np.isnan(out["sub_grade_rank"]) and np.isnan(out["open_acc_ratio"])


def test_missing_issue_date_uses_today():
    out = engineer(base_loan(issue_d=None, earliest_cr_line="2000-01-01")).iloc[0]
    assert out["credit_history_years"] > 20


def test_replaced_and_dropped_columns(loans):
    X, _ = loans
    fe = LoanFeatureEngineer(drop=config.DROP_FEATURES).fit(X)
    out = fe.transform(X)
    for c in ["sub_grade", "emp_length", "emp_title", "issue_d", "earliest_cr_line"] + config.DROP_FEATURES:
        assert c not in out
    assert list(fe.get_feature_names_out()) == list(out.columns)


def test_quantile_clipper_learns_on_fit_data_only():
    train = pd.DataFrame({"inc": np.arange(1, 1001, dtype=float), "flag": [0, 1] * 500})
    clip = QuantileClipper(quantiles=(0.01, 0.99)).fit(train)
    out = clip.transform(pd.DataFrame({"inc": [-5.0, 500.0, 1e9], "flag": [1, 0, 1]}))
    lo, hi = np.quantile(train["inc"], [0.01, 0.99])
    assert out["inc"].tolist() == pytest.approx([lo, 500.0, hi])
    assert out["flag"].tolist() == [1, 0, 1]          # binary flags are never clipped
    assert "flag" not in clip.lower_
