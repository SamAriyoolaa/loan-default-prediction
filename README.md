# Loan Default Prediction

Predict, at listing time, whether a LendingClub loan will be charged off. The pipeline builds a
leakage-free cohort of matured loans, engineers affordability, credit-history and employment features,
compares Logistic Regression, Random Forest, XGBoost and a stacking ensemble optimised for **F1**, and
explains what drives default.

| | |
|---|---|
| **Task** | Binary classification (charged off = 1), optimising F1 for the default class |
| **Data** | LendingClub loans issued 2007-2013 that reached maturity: 191,065 loans, 13.6% default; stratified 100,000-loan modelling sample, 27 raw listing-time fields |
| **Selected model** | Logistic Regression (L1, C = 0.1, class weights), threshold 0.536 |
| **Test results** | F1 0.322, recall 0.537, precision 0.230, ROC-AUC 0.684, PR-AUC 0.258 (base rate 0.136) |

## Contents
- [Dataset](#dataset) · [Repository structure](#repository-structure) · [Setup](#setup) · [How to run](#how-to-run)
- [Method](#method) · [Results](#results) · [Key findings](#key-findings) · [Model selection](#model-selection)
- [Deployment](#deployment) · [Assumptions and limitations](#assumptions-and-limitations) · [Author and licence](#author-and-licence)

## Dataset
- **Source:** LendingClub's public loan files, as published on Kaggle,
  [wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
  (`accepted_2007_to_2018Q4.csv`). The scripted download uses the same records from the GitHub
  repository [kuhnrl30/LendingClubData](https://github.com/kuhnrl30/LendingClubData), an October 2017
  snapshot, because Kaggle requires a login.
- **Cohort rules** (`src/data.py`):
  - Loans issued 2007-2013 whose full term ended by the snapshot, so every loan has a final outcome.
  - Status *Charged Off* = 1, *Fully Paid* = 0; loans outside LendingClub's credit policy are excluded.
  - This gives 191,065 loans, 13.6% default.
  - Only listing-time fields are kept: no payments, recoveries or post-origination dates.
- **Features (27 raw fields):**
  - Loan: amount, term, interest rate, instalment, sub-grade, purpose, listing status.
  - Borrower: income, employment length and title, home ownership, verification status, state.
  - Credit file: DTI, delinquencies, inquiries, open and total accounts, revolving balance and
    utilisation, public records, bankruptcies, mortgage accounts, months since last delinquency or
    record, earliest credit line, issue date.
- **Download:**
  - `python -m src.data --download` clones the repository, reads the yearly `.rda` files with
    `pyreadr`, applies the cohort rules and writes `data/raw/lending_club_matured_2007_2013.csv`.
    The SHA-256 of the result is checked.
  - Alternatively: `python -m src.data --from-kaggle path/to/accepted_2007_to_2018Q4.csv`.
- `data/sample/` holds a 400-loan sample (used by the tests) and `example_input.json`.

## Repository structure
```
loan-default-prediction/
├── README.md
├── LICENSE                     MIT
├── requirements.txt            pinned versions used for the reported results
├── Makefile                    make data | train | quick | test | predict | notebook
├── pytest.ini
├── .github/workflows/tests.yml CI: unit tests on every push
├── data/
│   ├── raw/                    matured-loan cohort CSV (git-ignored; built by src/data.py)
│   ├── processed/
│   └── sample/                 lending_club_sample_400.csv, example_input.json
├── notebooks/
│   └── loan_default_prediction.ipynb   cohort -> EDA -> features -> models -> evaluation -> drivers (executed)
├── src/
│   ├── config.py               cohort rules, schema, drop list with reasons, CV/selection settings, economics
│   ├── data.py                 download / Kaggle import, cohort builder, loading, deterministic cleaning
│   ├── features.py             LoanFeatureEngineer (income ratios, DTI with loan, tenure bins, ...), QuantileClipper
│   ├── preprocessing.py        Pipeline: features -> winsorise -> impute/scale/one-hot -> model
│   ├── models.py               LR, RF, XGBoost, Stacking + search spaces, importance helpers
│   ├── train.py                tuning, stratified CV, one-SE selection, test evaluation, artifact export
│   └── predict.py              validated single-application scoring (CLI + Python API)
├── models/
│   └── loan_default_model.joblib   selected pipeline + threshold + input schema + metadata
├── reports/
│   ├── metrics_table.csv, cv_fold_metrics.csv, best_params.json, summary.json
│   ├── classification_report.txt, permutation_importance.csv, model_feature_importance.csv
│   └── figures/                EDA, confusion matrices, ROC/PR, threshold trade-off, learning curves, importance
└── tests/                      test_features.py, test_preprocessing.py, test_predict.py (34 tests)
```

Shared code (EDA tables and plots, classification metrics, threshold selection and evaluation plots,
seeding, logging and artifact I/O) lives in [ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit), a
small package used by all four of my projects and installed by `requirements.txt`.

## Setup
```bash
git clone https://github.com/SamAriyoolaa/loan-default-prediction.git && cd loan-default-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10 or newer; `git` is needed for the scripted download. Results were produced with Python
3.13 and the pinned versions.

## How to run
| Step | Command | Output |
|---|---|---|
| Build the cohort | `python -m src.data --download` (about 200 MB clone) | `data/raw/lending_club_matured_2007_2013.csv` |
| Train and evaluate | `python -m src.train` (about 25 min on 2 cores) | `models/`, `reports/` |
| Smoke run | `python -m src.train --quick` | `reports/quick/` (does not touch the saved model) |
| Unit tests | `pytest -q` | 34 tests; only the bundled sample is needed |
| Score one application | `python -m src.predict --input data/sample/example_input.json` | JSON with risk score and decision |
| Notebook | `jupyter notebook notebooks/loan_default_prediction.ipynb` | full analysis |

## Method
- **Leakage control:** only matured loans and only listing-time fields are used. Every learned step
  sits inside one Pipeline fitted on training folds; the test set is used once.
- **Missing values:**
  - Months since last record (92% missing) and since last delinquency (60%) are blank because nothing
    happened, so they become flags (`has_public_record_history`, `ever_delinquent`) and a recency
    feature where "never" = 120 months.
  - `mort_acc` (25%, not reported before 2012) is median-imputed.
  - Missing employment length becomes its own `unknown` bin, because it is informative (19% default vs 13-14%).
  - The 2007-2008 files store 0 for "none", which is converted to missing.
- **Outliers:** income and balances have plausible long tails (income up to $6.1M). Rows are kept;
  continuous features are winsorised at the 0.5/99.5th percentiles learned on the training fold, and
  income is also log-transformed.
- **Engineered features:**
  - loan-to-income and payment-to-income;
  - **DTI including the new loan** (LendingClub's DTI excludes it);
  - revolving balance-to-income and log income;
  - credit history length in years and open/total account ratio;
  - employment tenure in years and in bins (`<1y`, `1-3y`, `4-6y`, `7-9y`, `10y+`, `unknown`);
  - sub-grade as an ordinal 1-35, and delinquency and public-record flags.
- **Encoding and scaling:** ordinal sub-grade; one-hot for nominal fields, with levels under 200
  pooled and unseen levels tolerated; StandardScaler for the penalised logistic regression (trees
  are unaffected).
- **Feature selection:**
  - Mutual information and VIF on the training split.
  - Dropped: `grade` (implied by sub-grade), `installment` (a deterministic function of amount, rate
    and term), constant `application_type`, near-constant collections fields, three bureau totals that
    only exist from 2012, and the two sparse months-since fields (replaced by flags).
  - The L1 penalty selected by the search zeroes 24 of 71 one-hot columns.
- **Imbalance:** class weights (`balanced`, XGBoost `scale_pos_weight` = 6.35) plus an F1-tuned threshold.
- **Models:** Logistic Regression, Random Forest, XGBoost, and Stacking (the three tuned pipelines
  combined by a logistic regression on 3-fold out-of-fold probabilities).
- **Tuning:** GridSearchCV (LR) / RandomizedSearchCV (RF, XGBoost) on PR-AUC, stratified 3-fold, on a
  40,000-loan stratified subsample of the training set.
- **Threshold and CV:** stratified 5-fold out-of-fold predictions on all 80,000 training loans; the
  threshold maximises F1.
- **Selection rule:** the simplest model within one standard error of the best CV F1.
- **Seeds:** `RANDOM_STATE = 42` throughout.

## Results
5-fold CV on the training set (80,000 loans) and the untouched test set (20,000 loans, 2,723 defaults):

| Model | CV F1 | CV F1 SD | CV PR-AUC | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.322 | 0.009 | 0.252 | 0.536 | 0.692 | 0.230 | 0.537 | 0.322 | 0.684 | 0.258 |
| Random Forest | 0.318 | 0.010 | 0.246 | 0.501 | 0.683 | 0.226 | 0.548 | 0.320 | 0.681 | 0.257 |
| XGBoost | 0.322 | 0.009 | 0.254 | 0.542 | 0.696 | 0.232 | 0.535 | 0.324 | 0.686 | 0.262 |
| Stacking (LR + RF + XGBoost) | 0.322 | 0.007 | 0.255 | 0.556 | 0.703 | 0.236 | 0.526 | 0.325 | 0.687 | 0.263 |

Base rate 0.136: a random model has PR-AUC 0.136, and flagging everyone gives F1 0.240.

## Key findings
1. **All four models tie.** CV F1 is 0.318-0.322 with fold SD of about 0.009. XGBoost and the stack beat
   the logistic regression in only 2 of 5 folds, by less than 0.001. The test set agrees.
2. **The ceiling is low, and that is the honest result.** At the F1 threshold the model catches 54% of
   defaults, and 23% of flagged loans default, against a 13.6% base rate. ROC-AUC is 0.68. Listing data,
   which already contains LendingClub's grade, leaves little room: most of what decides default (job
   loss, illness) happens after the listing.
3. **Risk ranking is useful even so.** The riskiest score decile defaults at 30%, the safest at 3% (a
   10x spread). That is valuable for pricing, limits and review queues.
4. **Default drivers** (permutation importance, then coefficient direction):
   - Interest rate and sub-grade (A: 6% default, F/G: about 30%).
   - Term: 60-month loans default at 25% vs 12% for 36-month loans.
   - Income: protective, at -0.19 log-odds per SD of log income.
   - Loan-to-income: +0.16 per SD, with its top quintile at 19.6% default vs 10.9% for the bottom.
   - Purpose: small business carries +0.56 log-odds (25% default).
   - Recent credit inquiries: +0.13 per SD.
   - Missing employment information: 19% default when tenure is unknown.
   - Loan size on its own is not risky once income is known; the burden relative to income is.
5. **Engineered ratios beat raw fields.** Post-loan DTI spreads default from 9.6% to 18.0% across
   quintiles, versus 11.0% to 16.6% for LendingClub's DTI. Loan-to-income and payment-to-income rank
   just behind the pricing variables in mutual information.
6. **Verification paradox:** verified-income loans default more in raw data (14.9% vs 12.4%), but less
   once grade and income are controlled for. LendingClub verified the riskier applications.
7. **Learning curves:**
   - The logistic regression has converged (train 0.254 vs validation 0.247 PR-AUC): high bias, so new
     information, not more rows, would help.
   - XGBoost has more variance (0.325 vs 0.245) and gains slowly with data.

## Model selection
**Logistic Regression** (L1, C = 0.1, balanced class weights), threshold 0.536:
- **Metric:** the best CV F1 (0.322), with XGBoost and the stack within 0.0002. By the one-standard-error
  rule, the simplest model is chosen. Test F1 is 0.322 (recall 0.537, precision 0.230).
- **Business cost:**
  - Credit decisions need explainable adverse-action reasons, and signed additive coefficients give them.
  - It trains in under 2 s (the stack takes 70 s) and is easy to monitor.
  - Under the illustrative economics (loss given default 70% of principal, lifetime margin on a good
    loan 12%), the F1 threshold rejects 32% of applications, avoids 54% of defaults and nets about
    **$6.6M on the $248M test portfolio** relative to approving everyone. That is close to the best
    threshold in the scan ($6.7M at 0.5).
- **Honest assessment:** 77% of rejected loans would have been repaid. The model refines LendingClub's
  grade rather than replacing it, and is best used to rank risk (pricing, limits, manual review)
  rather than as a hard accept/reject rule.

## Deployment
The bundle `models/loan_default_model.joblib` holds the whole Pipeline, the F1 threshold and the input
schema (training ranges and allowed categories).

**Command line**
```bash
python -m src.predict --input data/sample/example_input.json
python -m src.predict --json '{"loan_amnt": 10000, "term": 36, "int_rate": 0.13, "annual_inc": 55000, "dti": 18.2, "sub_grade": "C1"}'
```
Output for the example (a test-set loan that was charged off: $15,000, 36 months, 16.8%, grade D2,
income $42,000):
```json
{"prediction": 1, "label": "default", "risk_score": 0.68144, "threshold": 0.536314, "model": "Logistic Regression", "warnings": []}
```
The minimal application above returns `{"label": "fully paid", "risk_score": 0.534161, "threshold": 0.536314}`.

- Required fields: `loan_amnt`, `term`, `int_rate`, `annual_inc`, `dti`, `sub_grade`. Other fields are
  imputed from training statistics, so supplying the full application gives a better score.
  `installment` is derived from amount, rate and term if it is absent; `issue_d` defaults to today.
- Validation:
  - Missing required fields, non-numeric or infinite numbers, booleans, unparseable or future dates,
    and malformed JSON are rejected with exit code 1 and a JSON error.
  - Unseen categories, out-of-range values and unknown fields produce warnings.
- `risk_score` ranks applications but is **not a calibrated probability**: class weighting inflates
  it (mean score 0.46 vs a 13.6% default rate). The observed default rate by score band is in the
  Key findings above. If calibrated PDs are needed (pricing, expected loss), wrap the model in
  `CalibratedClassifierCV`.

**Python (batch job or API endpoint)**
```python
from src.predict import load_model, predict_record
bundle = load_model()                       # load once at start-up
predict_record({"loan_amnt": 10000, "term": 36, "int_rate": 0.13, "annual_inc": 55000,
                "dti": 18.2, "sub_grade": "C1"}, bundle)
```
To serve over HTTP, wrap `predict_record` in a FastAPI/Flask handler that loads the bundle once.
`python -m src.train` rebuilds the model and every report deterministically.

## Assumptions and limitations
- **LendingClub's own grade and rate are used as inputs.** They are known to an investor at listing
  time, but they already encode LendingClub's credit model. The model therefore refines that pricing
  rather than replacing it; removing them would test pure borrower data.
- **Random, not out-of-time, split.** Loans span 2007-2013, including the financial crisis. A
  deployment check should train on earlier vintages and test on later ones.
- **Matured-loan cohort.** 60-month loans issued after October 2012 are excluded (not matured), so
  60-month loans are under-represented relative to later years.
- **100,000-loan sample.** The learning curves show the selected model has converged, so the full
  191,065 loans would not change the conclusion. Set `SAMPLE_ROWS = None` to use them.
- **Illustrative economics:** loss given default 70% of principal, lifetime margin on a good loan 12%
  (`config.py`). Replace them with portfolio figures before using the cost analysis.
- Collinear inputs (interest rate vs sub-grade, income vs income ratios) make individual coefficients
  unreliable as isolated effects; drivers are read from permutation importance.

## Author and licence
Built by [SamAriyoolaa](https://github.com/SamAriyoolaa). Released under the MIT License (see
`LICENSE`).

Other projects in this series:
- [Credit card fraud detection](https://github.com/SamAriyoolaa/credit-card-fraud-detection)
- [Customer churn prediction](https://github.com/SamAriyoolaa/customer-churn-prediction)
- [House price prediction](https://github.com/SamAriyoolaa/house-price-prediction)
- [ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit): the shared helpers these projects install
