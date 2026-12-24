"""Central configuration: paths, seeds, cohort rules, feature lists and evaluation settings.

Every assumption that affects results is written here so it can be reviewed and changed in one place.
"""
from pathlib import Path

PROJECT_NAME = "loan-default"
RANDOM_STATE = 42
N_JOBS = 2

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DATA = RAW_DIR / "lending_club_matured_2007_2013.csv"
SOURCE_REPO = "https://github.com/kuhnrl30/LendingClubData"   # R package mirroring LendingClub's public files
KAGGLE_URL = "https://www.kaggle.com/datasets/wordsforthewise/lending-club"  # same data, accepted_2007_to_2018Q4.csv
RAW_SHA256 = "27d0bd185336840ec893e18e376b55ca1ae7c0a424108610b78d6dfed393e3e7"
MODEL_PATH = ROOT / "models" / "loan_default_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------- cohort
# Only loans whose full term had ended by the data snapshot are used, so every loan has a final
# outcome (Fully Paid or Charged Off). Including younger loans would bias the sample toward early
# defaulters and early payoffs. Loans flagged "Does not meet the credit policy" are excluded.
ISSUE_YEARS = range(2007, 2014)
SNAPSHOT_DATE = "2017-10-01"          # date of the source snapshot; maturity = issue_d + term months
TARGET = "default"
POSITIVE_STATUS = ["Charged Off"]
NEGATIVE_STATUS = ["Fully Paid"]

# 191,065 matured loans are available; a stratified sample keeps a full run near 20 minutes on 2 CPU
# cores. Set to None to use every loan (results change little; see the learning curves).
SAMPLE_ROWS = 100_000

# ---------------------------------------------------------------- columns
SOURCE_COLUMNS = [
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade", "emp_title", "emp_length",
    "home_ownership", "annual_inc", "verification_status", "issue_d", "loan_status", "purpose", "addr_state",
    "dti", "delinq_2yrs", "earliest_cr_line", "inq_last_6mths", "mths_since_last_delinq",
    "mths_since_last_record", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "initial_list_status", "application_type", "mort_acc", "pub_rec_bankruptcies",
    "collections_12_mths_ex_med", "acc_now_delinq", "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim",
]

# Information known when the application is listed. Post-origination fields (payments received,
# recoveries, last payment date, hardship flags) are never loaded: they would leak the outcome.
# grade, sub_grade and int_rate are LendingClub's own risk pricing, which is available to an investor
# at listing time; they are kept and their dominance is discussed in the notebook.
NUMERIC_FEATURES = [
    "loan_amnt", "term", "int_rate", "installment", "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "mort_acc", "pub_rec_bankruptcies",
]
CATEGORICAL_FEATURES = [
    "sub_grade", "emp_length", "home_ownership", "verification_status", "purpose", "addr_state",
    "initial_list_status",
]
DATE_FEATURES = ["issue_d", "earliest_cr_line"]   # used only to derive credit history length
TEXT_FEATURES = ["emp_title"]                      # used only for a "title provided" flag
RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + DATE_FEATURES + TEXT_FEATURES

# Dropped after EDA (reasons in the notebook, section 3):
#   grade                     -> fully determined by sub_grade (A1..G5 is kept as an ordinal)
#   application_type          -> constant (all Individual in this cohort)
#   acc_now_delinq,
#   collections_12_mths_ex_med -> >99.7% zeros
#   tot_coll_amt, tot_cur_bal,
#   total_rev_hi_lim          -> 35% missing because LendingClub only began reporting them in 2012
#   installment               -> a deterministic function of loan_amnt, int_rate and term; replaced by
#                                payment-to-income (VIF analysis)
#   mths_since_last_record    -> 91% missing; replaced by the has_public_record_history flag
#   mths_since_last_delinq    -> 59% missing because most borrowers were never delinquent; replaced by
#                                ever_delinquent + months_since_delinq ("never" = 120 months)
DROP_FEATURES = ["installment", "mths_since_last_record", "mths_since_last_delinq"]

REQUIRED_FIELDS = ["loan_amnt", "term", "int_rate", "annual_inc", "dti", "sub_grade"]
IGNORED_INPUT_FIELDS = ["loan_status", "grade", "id", "member_id"]

# ---------------------------------------------------------------- feature engineering
WINSOR_QUANTILES = (0.005, 0.995)        # outlier clipping, learned on training folds only
DELINQ_NEVER_MONTHS = 120                 # "never delinquent" is treated as 10+ years ago
EMP_TENURE_BINS = {"< 1 year": "<1y", "1 year": "1-3y", "2 years": "1-3y", "3 years": "1-3y",
                   "4 years": "4-6y", "5 years": "4-6y", "6 years": "4-6y", "7 years": "7-9y",
                   "8 years": "7-9y", "9 years": "7-9y", "10+ years": "10y+"}
RARE_CATEGORY_MIN = 200                   # categories rarer than this are grouped (addr_state, purpose)

# ---------------------------------------------------------------- evaluation
TEST_SIZE = 0.2
CV_FOLDS = 5
TUNE_FOLDS = 3
TUNE_MAX_ROWS = 40_000        # hyperparameter search on a stratified subsample of the training set
CV_MAX_ROWS = None            # out-of-fold estimates on the full training set
LEARNING_CURVE_MAX_ROWS = 40_000
LEARNING_CURVE_EXTRA = ["XGBoost", "Random Forest"]   # curves for these too, besides selected/baseline/top-CV
PERMUTATION_MAX_ROWS = 10_000

TUNING_SCORING = "average_precision"   # threshold-free, so tuning does not depend on the cut-off
PRIMARY_METRIC = "f1"                  # model selection and the decision threshold optimise F1
THRESHOLD_OBJECTIVE = "f1"
LEARNING_CURVE_SCORING = "average_precision"
IMPORTANCE_SCORING = "average_precision"
SELECTION_RULE = "one_se"              # simplest model within one standard error of the best CV F1
BASELINE_MODEL = "Logistic Regression"
CLASS_LABELS = ("fully paid", "default")

# Illustrative unit economics for the business discussion (assumptions, not LendingClub figures):
# a missed default loses roughly the unrecovered principal; a rejected good loan loses the interest margin.
LOSS_GIVEN_DEFAULT = 0.70     # share of the principal not recovered on a charged-off loan
MARGIN_ON_GOOD_LOAN = 0.12    # lifetime net interest earned on a fully paid loan, as a share of principal
