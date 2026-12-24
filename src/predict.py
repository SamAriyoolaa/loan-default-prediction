"""Score one loan application with the saved pipeline.

The saved bundle contains the full scikit-learn Pipeline (feature engineering, outlier clipping,
imputation, encoding, scaling and the model), so the application goes through exactly the
transformations used in training. Output: a default risk score, the F1-tuned decision and the
threshold used.

Examples:
    python -m src.predict --input data/sample/example_input.json
    python -m src.predict --json '{"field": "value", ...}'
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from . import config
from mltoolkit.utils import load_artifact


class InputValidationError(ValueError):
    """Raised when a record does not satisfy the model's input schema."""


def load_model(path: str | Path = config.MODEL_PATH) -> dict:
    bundle = load_artifact(path)
    if not isinstance(bundle, dict) or not {"pipeline", "threshold", "metadata"} <= set(bundle):
        raise RuntimeError(f"{path} is not a valid model bundle (expected pipeline, threshold, metadata).")
    return bundle


def read_record(input_path: str | None = None, json_text: str | None = None) -> dict:
    if bool(input_path) == bool(json_text):
        raise InputValidationError("Provide exactly one of --input (file) or --json (string).")
    if input_path:
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        json_text = path.read_text(encoding="utf-8")
    try:
        record = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise InputValidationError(f"Input is not valid JSON: {exc}") from exc
    if isinstance(record, list) and len(record) == 1:
        record = record[0]
    if not isinstance(record, dict):
        raise InputValidationError("Input must be a single JSON object (one record).")
    return record


def validate_record(record: dict, schema: dict) -> tuple[pd.DataFrame, list[str]]:
    """Check required fields, types and known categories; return a one-row DataFrame and warnings."""
    warnings: list[str] = []
    numeric, categorical = schema["numeric"], schema["categorical"]
    dates, text = schema.get("dates", []), schema.get("text", [])
    known = set(numeric) | set(categorical) | set(dates) | set(text)
    unknown = sorted(set(record) - known - set(getattr(config, "IGNORED_INPUT_FIELDS", [])))
    if unknown:
        warnings.append(f"Ignoring unknown fields: {unknown}")
    missing_required = [f for f in schema["required"] if record.get(f) in (None, "")]
    if missing_required:
        raise InputValidationError(f"Missing required field(s): {missing_required}")

    row: dict[str, Any] = {}
    for col, rng in numeric.items():
        val = record.get(col)
        if val is None or val == "":
            row[col] = float("nan")
            continue
        if isinstance(val, bool):
            raise InputValidationError(f"Field '{col}' must be numeric, got a boolean.")
        try:
            num = float(val)
        except (TypeError, ValueError):
            raise InputValidationError(f"Field '{col}' must be numeric, got {val!r}.") from None
        if math.isinf(num):
            raise InputValidationError(f"Field '{col}' must be finite.")
        if not math.isnan(num) and (num < rng["min"] or num > rng["max"]):
            warnings.append(f"'{col}'={num} is outside the training range [{rng['min']}, {rng['max']}]; "
                            "the prediction is an extrapolation.")
        row[col] = num
    for col, levels in categorical.items():
        val = record.get(col)
        if val is None or val == "":
            row[col] = float("nan")
            continue
        val = str(val)
        if val not in levels:
            warnings.append(f"'{col}'='{val}' was not seen in training; it is encoded as an unknown category.")
        row[col] = val
    for col in dates:
        val = record.get(col)
        if val is None or val == "":
            row[col] = None
            continue
        parsed = pd.to_datetime(str(val), errors="coerce")
        if pd.isna(parsed):
            raise InputValidationError(f"Field '{col}' must be a date such as '2013-06-01', got {val!r}.")
        if parsed > pd.Timestamp.today():
            raise InputValidationError(f"Field '{col}' is in the future: {val!r}.")
        row[col] = parsed.strftime("%Y-%m-%d")
    for col in text:
        val = record.get(col)
        row[col] = None if val is None else str(val)
    return pd.DataFrame([row]), warnings


def predict_record(record: dict, bundle: dict | None = None) -> dict:
    """Return the decision and the model's risk score.

    ``risk_score`` is in [0, 1] and orders cases by default risk, but it is **not a calibrated
    probability**: the model was trained with class weights (and the threshold tuned on these
    scores), which inflates scores relative to the true default rate. See the README for the observed
    default rate by score band.
    """
    bundle = bundle or load_model()
    frame, warnings = validate_record(record, bundle["metadata"]["schema"])
    proba = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    threshold = float(bundle["threshold"])
    label = int(proba >= threshold)
    return {
        "prediction": label,
        "label": config.CLASS_LABELS[label],
        "risk_score": round(proba, 6),
        "threshold": round(threshold, 6),
        "model": bundle["metadata"]["model_name"],
        "warnings": warnings,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=f"Score one record with the {config.PROJECT_NAME} model.")
    parser.add_argument("--input", help="path to a JSON file holding one record")
    parser.add_argument("--json", help="the record as a JSON string")
    parser.add_argument("--model", default=str(config.MODEL_PATH), help="path to the saved model bundle")
    args = parser.parse_args(argv)
    try:
        record = read_record(args.input, args.json)
        result = predict_record(record, load_model(args.model))
    except (InputValidationError, FileNotFoundError, RuntimeError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
