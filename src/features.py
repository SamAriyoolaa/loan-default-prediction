"""Domain feature engineering for LendingClub loans.

Everything here is either stateless (pure row-wise arithmetic) or learns its statistics in ``fit``,
so it can sit inside the scikit-learn Pipeline and be refitted on each training fold.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config

SUB_GRADES = [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)]
SUB_GRADE_RANK = {sg: i + 1 for i, sg in enumerate(SUB_GRADES)}   # A1 = 1 (safest) ... G5 = 35

ENGINEERED_NUMERIC = [
    "sub_grade_rank", "emp_length_years", "emp_title_provided", "credit_history_years",
    "log_annual_inc", "loan_to_income", "payment_to_income", "dti_with_loan", "revol_bal_to_income",
    "open_acc_ratio", "ever_delinquent", "months_since_delinq", "has_public_record_history",
]
ENGINEERED_CATEGORICAL = ["emp_tenure_bin"]
# order in which transform() appends the engineered columns (get_feature_names_out must match it)
CREATION_ORDER = ["sub_grade_rank", "emp_length_years", "emp_tenure_bin", "emp_title_provided",
                  "credit_history_years", "log_annual_inc", "loan_to_income", "payment_to_income", "dti_with_loan",
                  "revol_bal_to_income", "open_acc_ratio", "ever_delinquent", "months_since_delinq",
                  "has_public_record_history"]
# raw columns replaced by engineered versions
REPLACED = ["sub_grade", "emp_length", "emp_title", "issue_d", "earliest_cr_line"]


def amortized_payment(principal, annual_rate, months):
    """Monthly instalment of a fully amortising loan (used when `installment` is not supplied)."""
    r = np.asarray(annual_rate, dtype=float) / 12
    n = np.asarray(months, dtype=float)
    p = np.asarray(principal, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pay = np.where(r > 0, p * r / (1 - (1 + r) ** -n), p / n)
    return pay


def emp_years(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    if s.startswith("<"):
        return 0.0
    digits = "".join(ch for ch in s if ch.isdigit())
    return float(digits) if digits else np.nan


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    """Build affordability, credit-history and employment features from listing-time fields.

    * ``loan_to_income``      loan amount / annual income
    * ``payment_to_income``   12 x monthly instalment / annual income
    * ``dti_with_loan``       LendingClub's DTI excludes the new loan; this adds its payment back in
    * ``revol_bal_to_income`` revolving balance / annual income
    * ``log_annual_inc``      income is log-normal; the log is what a linear model needs
    * ``credit_history_years`` years between the first credit line and the listing date
    * ``emp_length_years`` and ``emp_tenure_bin`` (<1y, 1-3y, 4-6y, 7-9y, 10y+, unknown)
    * ``sub_grade_rank``      A1..G5 as an ordinal 1..35 (LendingClub's risk grade)
    * delinquency recency: ``ever_delinquent`` flag plus ``months_since_delinq`` with "never" = 120
    * ``has_public_record_history`` flag (replaces the 91%-missing months-since-record field)

    If ``issue_d`` is missing at prediction time the listing date is taken to be today.
    """

    def __init__(self, drop: list[str] | None = None):
        self.drop = drop

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        income = pd.to_numeric(df["annual_inc"], errors="coerce").where(lambda s: s > 0)
        rate = pd.to_numeric(df["int_rate"], errors="coerce")
        term = pd.to_numeric(df["term"], errors="coerce")
        amount = pd.to_numeric(df["loan_amnt"], errors="coerce")
        installment = pd.to_numeric(df.get("installment"), errors="coerce") if "installment" in df else \
            pd.Series(np.nan, index=df.index)
        installment = installment.fillna(pd.Series(amortized_payment(amount, rate, term), index=df.index))

        df["sub_grade_rank"] = df["sub_grade"].map(SUB_GRADE_RANK).astype(float)
        df["emp_length_years"] = df["emp_length"].map(emp_years).astype(float)
        df["emp_tenure_bin"] = df["emp_length"].map(config.EMP_TENURE_BINS).fillna("unknown")
        title = df["emp_title"].astype("string").str.strip()
        df["emp_title_provided"] = (title.notna() & (title != "")).astype(float)

        issued = pd.to_datetime(df["issue_d"], errors="coerce").fillna(pd.Timestamp(date.today()))
        first_line = pd.to_datetime(df["earliest_cr_line"], errors="coerce")
        df["credit_history_years"] = ((issued - first_line).dt.days / 365.25).clip(lower=0)

        df["log_annual_inc"] = np.log(income)
        df["loan_to_income"] = amount / income
        df["payment_to_income"] = 12 * installment / income
        df["dti_with_loan"] = pd.to_numeric(df["dti"], errors="coerce") + 100 * df["payment_to_income"]
        df["revol_bal_to_income"] = pd.to_numeric(df["revol_bal"], errors="coerce") / income
        total_acc = pd.to_numeric(df["total_acc"], errors="coerce").where(lambda s: s > 0)
        df["open_acc_ratio"] = (pd.to_numeric(df["open_acc"], errors="coerce") / total_acc).clip(upper=1)

        delinq = pd.to_numeric(df["mths_since_last_delinq"], errors="coerce")
        df["ever_delinquent"] = (delinq.notna() | (pd.to_numeric(df["delinq_2yrs"], errors="coerce") > 0)).astype(float)
        df["months_since_delinq"] = delinq.fillna(config.DELINQ_NEVER_MONTHS).clip(upper=config.DELINQ_NEVER_MONTHS)
        record = pd.to_numeric(df["mths_since_last_record"], errors="coerce")
        df["has_public_record_history"] = (record.notna() | (pd.to_numeric(df["pub_rec"], errors="coerce") > 0)).astype(float)

        df = df.drop(columns=[c for c in REPLACED if c in df])
        drop = [c for c in (self.drop or []) if c in df]
        return df.drop(columns=drop)

    def get_feature_names_out(self, input_features=None):
        base = [c for c in self.feature_names_in_ if c not in REPLACED]
        names = base + [c for c in CREATION_ORDER if c not in base]
        return np.asarray([c for c in names if c not in (self.drop or [])], dtype=object)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns at quantiles learned on the training data.

    Binary flags and columns with at most ``min_unique`` distinct values are left untouched. Clipping
    limits the leverage of extreme incomes and balances on the logistic regression; tree models are
    unaffected by monotone clipping except at the extremes.
    """

    def __init__(self, quantiles=(0.005, 0.995), min_unique: int = 3):
        self.quantiles = quantiles
        self.min_unique = min_unique

    def fit(self, X: pd.DataFrame, y=None):
        num = X.select_dtypes(include="number")
        cols = [c for c in num if num[c].nunique(dropna=True) >= self.min_unique]
        lo, hi = self.quantiles
        self.lower_ = num[cols].quantile(lo).to_dict()
        self.upper_ = num[cols].quantile(hi).to_dict()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for c, lo in self.lower_.items():
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce").clip(lo, self.upper_[c])
        return df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
