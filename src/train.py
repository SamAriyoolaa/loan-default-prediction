"""End-to-end training: tuning, stratified CV, threshold selection, test evaluation,
model comparison, learning curves, feature importance and artifact export.

Usage:
    python -m src.train            # full run (writes models/ and reports/)
    python -m src.train --quick    # small smoke run for CI (fewer rows / candidates)
"""
from __future__ import annotations

import argparse
import platform
import re
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split

from . import config, data, models, preprocessing
from mltoolkit.classification import (
    choose_threshold,
    classification_metrics,
    plot_confusion_matrices,
    plot_importance,
    plot_learning_curve,
    plot_roc_pr,
    plot_threshold_tradeoff,
    report_text,
)
from mltoolkit.utils import ensure_dir, get_logger, save_artifact, save_json, set_seed

log = get_logger(config.PROJECT_NAME)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _quick(name: str, default):
    """Row limits for --quick smoke runs; a project can raise them (QUICK_ROWS, QUICK_TUNE, ...)
    when its positive class is too rare for the defaults (e.g. fraud at 0.17%)."""
    return getattr(config, f"QUICK_{name}", default)


def _subsample(X, y, n, seed):
    if n is None or len(X) <= n:
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X_s, y_s


def tune(spec, X, y, quick: bool):
    """Hyperparameter search on (a stratified subsample of) the training set."""
    pipe = spec.build()
    if not spec.param_grid:
        return pipe, {}, 0.0
    Xs, ys = _subsample(X, y, config.TUNE_MAX_ROWS if not quick else _quick("TUNE", 2000), config.RANDOM_STATE)
    cv = StratifiedKFold(n_splits=config.TUNE_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    common = dict(scoring=config.TUNING_SCORING, cv=cv, n_jobs=config.N_JOBS, refit=False, error_score="raise")
    if spec.search == "grid":
        search = GridSearchCV(pipe, spec.param_grid, **common)
    else:
        n_iter = spec.n_iter if not quick else 2
        search = RandomizedSearchCV(pipe, spec.param_grid, n_iter=n_iter, random_state=config.RANDOM_STATE, **common)
    t0 = time.perf_counter()
    search.fit(Xs, ys)
    elapsed = time.perf_counter() - t0
    log.info("  %s: best %s = %.4f with %s", spec.name, config.TUNING_SCORING, search.best_score_, search.best_params_)
    return pipe.set_params(**search.best_params_), search.best_params_, elapsed


def cross_validate_oof(pipe, X, y, quick: bool):
    """Stratified K-fold out-of-fold probabilities (every transformer refit inside each fold)."""
    folds = config.CV_FOLDS if not quick else 2
    Xc, yc = _subsample(X, y, config.CV_MAX_ROWS if not quick else _quick("CV", 3000), config.RANDOM_STATE)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    oof = np.full(len(Xc), np.nan)
    fold_ids = np.zeros(len(Xc), dtype=int)
    for k, (tr, va) in enumerate(cv.split(Xc, yc)):
        est = clone(pipe).fit(Xc.iloc[tr], yc.iloc[tr])
        oof[va] = est.predict_proba(Xc.iloc[va])[:, 1]
        fold_ids[va] = k
    return Xc, yc, oof, fold_ids


def fold_metrics(y, oof, fold_ids, threshold):
    rows = [classification_metrics(y.iloc[fold_ids == k], oof[fold_ids == k], threshold) for k in np.unique(fold_ids)]
    return pd.DataFrame(rows)


def select_model(table: pd.DataFrame) -> str:
    """Choose the model from cross-validation results only (the test set is never used to choose).

    One-standard-error rule: take the best CV mean of the primary metric, then among all
    models within one standard error of it (SE = fold std / sqrt(folds)) pick the simplest
    (lowest models.complexity_rank). Differences smaller than the fold-to-fold noise are not
    evidence that a more complex model is better.
    """
    mean_col, std_col = f"cv_{config.PRIMARY_METRIC}_mean", f"cv_{config.PRIMARY_METRIC}_std"
    ranked = table.sort_values(mean_col, ascending=False)
    top = ranked.iloc[0]
    if getattr(config, "SELECTION_RULE", "best") != "one_se":
        return top["model"]
    se = top[std_col] / np.sqrt(config.CV_FOLDS)
    close = ranked[ranked[mean_col] >= top[mean_col] - se].copy()
    close["rank"] = close["model"].map(models.complexity_rank)
    return close.sort_values(["rank", mean_col], ascending=[True, False]).iloc[0]["model"]


def raw_schema(X: pd.DataFrame) -> dict:
    """Input contract stored with the model and enforced by src/predict.py."""
    schema = {"numeric": {}, "categorical": {}, "required": list(config.REQUIRED_FIELDS)}
    for col in config.NUMERIC_FEATURES:
        s = pd.to_numeric(X[col], errors="coerce")
        schema["numeric"][col] = {"min": float(s.min()), "max": float(s.max())}
    for col in config.CATEGORICAL_FEATURES:
        schema["categorical"][col] = sorted(map(str, X[col].dropna().unique().tolist()))
    schema["dates"] = list(config.DATE_FEATURES)   # ISO dates, parsed and checked by predict.py
    schema["text"] = list(config.TEXT_FEATURES)    # free text, passed through
    return schema


def run(quick: bool = False) -> dict:
    set_seed(config.RANDOM_STATE)
    # quick smoke runs write to reports/quick/ so they never overwrite the real results
    rep_dir = ensure_dir(config.REPORTS_DIR / "quick" if quick else config.REPORTS_DIR)
    fig_dir = ensure_dir(rep_dir / "figures" if quick else config.FIGURES_DIR)

    X, y = data.load_dataset()
    if quick:
        X, y = _subsample(X, y, _quick("ROWS", 4000), config.RANDOM_STATE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    log.info("train %s rows (positive rate %.4f), test %s rows", len(X_train), y_train.mean(), len(X_test))

    results, fitted, cv_tables, best_params = [], {}, [], {}
    test_curves = {}
    for spec in models.get_model_specs(fitted):
        log.info("Model: %s", spec.name)
        pipe, params, tune_time = tune(spec, X_train, y_train, quick)
        best_params[spec.name] = params
        Xc, yc, oof, fold_ids = cross_validate_oof(pipe, X_train, y_train, quick)
        threshold = choose_threshold(yc, oof, config.THRESHOLD_OBJECTIVE)
        folds = fold_metrics(yc, oof, fold_ids, threshold)
        folds.insert(0, "model", spec.name)
        cv_tables.append(folds)

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = pipe.predict_proba(X_test)[:, 1]
        pred_time = time.perf_counter() - t0
        fitted[spec.name] = pipe
        test_curves[spec.name] = (y_test.to_numpy(), proba, threshold)

        m = classification_metrics(y_test, proba, threshold)
        row = {"model": spec.name, "imbalance_handling": spec.imbalance,
               f"cv_{config.PRIMARY_METRIC}_mean": folds[config.PRIMARY_METRIC].mean(),
               f"cv_{config.PRIMARY_METRIC}_std": folds[config.PRIMARY_METRIC].std(),
               "cv_pr_auc_mean": folds["pr_auc"].mean(),
               **{f"test_{k}": v for k, v in m.items()},
               "tune_seconds": tune_time, "fit_seconds": fit_time, "predict_ms_per_1k": 1000 * pred_time / len(X_test) * 1000}
        results.append(row)
        log.info("  CV %s %.4f +/- %.4f | test %s %.4f", config.PRIMARY_METRIC, row[f"cv_{config.PRIMARY_METRIC}_mean"],
                 row[f"cv_{config.PRIMARY_METRIC}_std"], config.PRIMARY_METRIC, m[config.PRIMARY_METRIC])

    table = pd.DataFrame(results)
    best_name = select_model(table)
    best = fitted[best_name]
    threshold = test_curves[best_name][2]
    table["selected"] = table["model"] == best_name
    table.round(4).to_csv(rep_dir / "metrics_table.csv", index=False)
    pd.concat(cv_tables).round(4).to_csv(rep_dir / "cv_fold_metrics.csv", index=False)
    save_json(best_params, rep_dir / "best_params.json")

    # ----------------------------------------------------------------- figures
    plot_confusion_matrices(test_curves, fig_dir / "confusion_matrices.png", labels=config.CLASS_LABELS)
    plot_roc_pr(test_curves, fig_dir / "roc_pr_curves.png", prevalence=float(y_test.mean()))
    yb, pb, _ = test_curves[best_name]
    plot_threshold_tradeoff(yb, pb, threshold, fig_dir / "threshold_tradeoff.png",
                            f"{best_name}: precision / recall / F1 vs threshold (test)")
    with open(rep_dir / "classification_report.txt", "w") as fh:
        for name, (yt, p, t) in test_curves.items():
            fh.write(f"== {name} (threshold {t:.4f}) ==\n{report_text(yt, p, t, config.CLASS_LABELS)}\n")

    lc_tables = {}
    top_cv_name = table.sort_values(f"cv_{config.PRIMARY_METRIC}_mean", ascending=False).iloc[0]["model"]
    extra = [n for n in getattr(config, "LEARNING_CURVE_EXTRA", []) if n in fitted]
    for name in dict.fromkeys([best_name, config.BASELINE_MODEL, top_cv_name, *extra]):
        Xl, yl = _subsample(X_train, y_train, config.LEARNING_CURVE_MAX_ROWS if not quick else _quick("LC", 2000), config.RANDOM_STATE)
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE)
        _, lc = plot_learning_curve(clone(fitted[name]), Xl, yl, cv, config.LEARNING_CURVE_SCORING,
                                    fig_dir / f"learning_curve_{slug(name)}.png",
                                    f"Learning curve: {name}", n_jobs=config.N_JOBS)
        lc_tables[name] = lc.to_dict(orient="list")

    Xp, yp = _subsample(X_test, y_test, config.PERMUTATION_MAX_ROWS if not quick else _quick("PERM", 800), config.RANDOM_STATE)
    perm = permutation_importance(best, Xp, yp, scoring=config.IMPORTANCE_SCORING, n_repeats=5 if not quick else 2,
                                  random_state=config.RANDOM_STATE, n_jobs=1)
    perm_imp = pd.Series(perm.importances_mean, index=Xp.columns).sort_values(ascending=False)
    perm_imp.round(5).to_csv(rep_dir / "permutation_importance.csv", header=["importance"])
    plot_importance(perm_imp, fig_dir / "permutation_importance.png",
                    f"{best_name}: permutation importance on test set ({config.IMPORTANCE_SCORING} drop)")
    native = models.native_importance(best)
    if native is not None:
        native.round(5).to_csv(rep_dir / "model_feature_importance.csv", header=["importance"])
        plot_importance(native, fig_dir / "model_feature_importance.png", f"{best_name}: model-based importance")

    metadata = {
        "project": config.PROJECT_NAME, "model_name": best_name, "threshold": threshold,
        "threshold_objective": str(config.THRESHOLD_OBJECTIVE), "primary_metric": config.PRIMARY_METRIC,
        "positive_label": config.CLASS_LABELS[1], "schema": raw_schema(X_train),
        "test_metrics": classification_metrics(y_test, test_curves[best_name][1], threshold),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "random_state": config.RANDOM_STATE,
        "n_train": len(X_train), "n_test": len(X_test), "quick_mode": quick,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    if not quick:
        save_artifact({"pipeline": best, "threshold": threshold, "metadata": metadata}, config.MODEL_PATH)
    save_json({"selected_model": best_name, "metadata": metadata, "learning_curves": lc_tables},
              rep_dir / "summary.json")
    log.info("Selected %s (threshold %.4f). Artifacts written.", best_name, threshold)
    return {"table": table, "best_name": best_name, "threshold": threshold}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=f"Train and evaluate {config.PROJECT_NAME} models.")
    parser.add_argument("--quick", action="store_true", help="small, fast smoke run (does not overwrite the saved model)")
    args = parser.parse_args(argv)
    out = run(quick=args.quick)
    print(out["table"].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
