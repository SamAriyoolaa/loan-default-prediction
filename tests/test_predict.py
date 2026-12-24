import json

import pytest

from src import config
from src.predict import InputValidationError, load_model, main, predict_record, read_record
from mltoolkit.utils import save_artifact


def test_valid_record(tiny_bundle, one_loan):
    bundle, _ = tiny_bundle
    out = predict_record(one_loan, bundle)
    assert 0 <= out["risk_score"] <= 1
    assert out["prediction"] == int(out["risk_score"] >= out["threshold"])
    assert out["label"] in config.CLASS_LABELS


def test_matches_pipeline(tiny_bundle, loans, one_loan):
    bundle, _ = tiny_bundle
    X, _ = loans
    expected = bundle["pipeline"].predict_proba(X.iloc[[0]])[0, 1]
    assert predict_record(one_loan, bundle)["risk_score"] == pytest.approx(expected, abs=1e-6)


def test_minimal_application(tiny_bundle):
    bundle, _ = tiny_bundle
    rec = {"loan_amnt": 10000, "term": 36, "int_rate": 0.13, "annual_inc": 55000, "dti": 18.2, "sub_grade": "C1"}
    out = predict_record(rec, bundle)
    assert 0 <= out["risk_score"] <= 1


def test_missing_required_field(tiny_bundle, one_loan):
    bundle, _ = tiny_bundle
    one_loan.pop("annual_inc")
    with pytest.raises(InputValidationError, match="annual_inc"):
        predict_record(one_loan, bundle)


@pytest.mark.parametrize("field,value,msg", [("loan_amnt", "ten thousand", "numeric"), ("int_rate", float("inf"), "finite"),
                                             ("term", True, "boolean"), ("issue_d", "not a date", "date"),
                                             ("earliest_cr_line", "2999-01-01", "future")])
def test_invalid_values(tiny_bundle, one_loan, field, value, msg):
    bundle, _ = tiny_bundle
    one_loan[field] = value
    with pytest.raises(InputValidationError, match=msg):
        predict_record(one_loan, bundle)


def test_warnings_for_unseen_and_out_of_range(tiny_bundle, one_loan):
    bundle, _ = tiny_bundle
    one_loan.update({"purpose": "spaceship", "annual_inc": 9e7, "favourite_colour": "blue"})
    warnings = " ".join(predict_record(one_loan, bundle)["warnings"])
    assert "not seen in training" in warnings and "outside the training range" in warnings
    assert "favourite_colour" in warnings


def test_read_and_load_errors(tmp_path):
    with pytest.raises(InputValidationError):
        read_record(None, "{bad json")
    with pytest.raises(InputValidationError):
        read_record(None, "[1, 2]")
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
    bad = tmp_path / "bad.joblib"
    save_artifact({"pipeline": None}, bad)
    with pytest.raises(RuntimeError):
        load_model(bad)


def test_cli(tiny_bundle, one_loan, tmp_path, capsys):
    _, path = tiny_bundle
    f = tmp_path / "loan.json"
    f.write_text(json.dumps(one_loan))
    assert main(["--input", str(f), "--model", str(path)]) == 0
    assert "risk_score" in json.loads(capsys.readouterr().out)
    assert main(["--json", '{"loan_amnt": 1000}', "--model", str(path)]) == 1


@pytest.mark.skipif(not config.MODEL_PATH.is_file(), reason="trained model not present")
def test_saved_model_scores_example():
    out = predict_record(read_record(str(config.ROOT / "data/sample/example_input.json")), load_model())
    assert 0 < out["risk_score"] < 1
