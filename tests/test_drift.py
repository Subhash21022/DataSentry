import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from datasentry.cli import app
from datasentry.core.drift import DriftDetector, _benjamini_hochberg


def test_identical_distributions_show_no_drift():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({"age": rng.normal(30, 5, 200)})
    cur = pd.DataFrame({"age": rng.normal(30, 5, 200)})
    result = DriftDetector(ref, cur).detect()
    assert result["columns"]["age"]["drift"] is False
    assert result["summary"]["drifted_columns"] == 0
    assert result["summary"]["drift_share"] == 0.0


def test_shifted_distributions_show_drift():
    rng = np.random.default_rng(42)
    ref = pd.DataFrame({"age": rng.normal(30, 5, 200)})
    cur = pd.DataFrame({"age": rng.normal(60, 5, 200)})
    result = DriftDetector(ref, cur).detect()
    col = result["columns"]["age"]
    assert col["drift"] is True
    assert col["ks_statistic"] > 0.5
    assert col["p_value"] < 0.05
    assert result["summary"]["drift_share"] == 1.0


def test_constant_missing_and_unshared_columns_do_not_crash():
    ref = pd.DataFrame({
        "const": [1.0] * 50,
        "with_nan": [1.0, np.nan] * 25,
        "only_ref": [1.0] * 50,
    })
    cur = pd.DataFrame({
        "const": [1.0] * 50,
        "with_nan": [1.0, np.nan] * 25,
    })
    result = DriftDetector(ref, cur).detect()
    assert result["columns"]["const"]["drift"] is False
    assert "only_ref" in result["skipped_columns"]


def test_invalid_alpha_raises():
    df = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(ValueError):
        DriftDetector(df, df, alpha=1.5)


def detect_one(ref_values, cur_values, **kwargs):
    ref = pd.DataFrame({"col": ref_values})
    cur = pd.DataFrame({"col": cur_values})
    return DriftDetector(ref, cur, **kwargs).detect()


def test_numeric_columns_keep_their_fields_and_name_the_test():
    result = detect_one([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
    assert result["columns"]["col"] == {
        "test": "ks",
        "ks_statistic": 1.0,
        "p_value": 0.028571,
        "drift": True,
        "reference_count": 4,
        "current_count": 4,
        "reference_mean": 2.5,
        "current_mean": 6.5,
        "missingness": {
            "reference_missing_count": 0,
            "current_missing_count": 0,
            "reference_missing_rate": 0.0,
            "current_missing_rate": 0.0,
            "chi2_statistic": 0.0,
            "p_value": 1.0,
            "drift": False,
        },
    }


def test_shifted_categories_show_drift():
    # Every expected count is 50, so chi-square = 4 * 30**2 / 50 = 72.
    result = detect_one(["a"] * 80 + ["b"] * 20, ["a"] * 20 + ["b"] * 80)
    assert result["columns"]["col"] == {
        "test": "chi_square",
        "chi2_statistic": 72.0,
        "p_value": 0.0,
        "drift": True,
        "reference_count": 100,
        "current_count": 100,
        "new_categories": [],
        "missing_categories": [],
        "missingness": {
            "reference_missing_count": 0,
            "current_missing_count": 0,
            "reference_missing_rate": 0.0,
            "current_missing_rate": 0.0,
            "chi2_statistic": 0.0,
            "p_value": 1.0,
            "drift": False,
        },
    }
    assert result["summary"]["drift_detected"] is True


def test_same_proportions_show_no_drift_for_different_sizes():
    result = detect_one(["a"] * 60 + ["b"] * 40, ["b"] * 400 + ["a"] * 600)
    col = result["columns"]["col"]
    assert col["drift"] is False
    assert col["chi2_statistic"] == 0.0
    assert col["p_value"] == 1.0


def test_alpha_applies_to_categories():
    # chi-square = 4.5 with one degree of freedom, p = 0.0339.
    ref, cur = ["a"] * 60 + ["b"] * 40, ["a"] * 45 + ["b"] * 55
    assert detect_one(ref, cur, alpha=0.05)["columns"]["col"]["drift"] is True
    assert detect_one(ref, cur, alpha=0.01)["columns"]["col"]["drift"] is False


def test_unseen_categories_are_tested_and_listed():
    result = detect_one(
        ["a"] * 50 + ["old"] * 50,
        ["a"] * 50 + ["new"] * 50,
    )
    col = result["columns"]["col"]
    assert col["drift"] is True
    assert col["new_categories"] == ["new"]
    assert col["missing_categories"] == ["old"]


def test_completely_replaced_category_shows_drift():
    col = detect_one(["a"] * 50, ["b"] * 50)["columns"]["col"]
    assert col["drift"] is True


def test_rare_categories_are_grouped():
    # Twenty one-off values on each side would swamp an ungrouped test.
    ref = ["a"] * 100 + ["b"] * 100 + [f"ref-{i}" for i in range(20)]
    cur = ["a"] * 100 + ["b"] * 100 + [f"cur-{i}" for i in range(20)]
    col = detect_one(ref, cur)["columns"]["col"]
    assert col["drift"] is False
    assert col["chi2_statistic"] == 0.0


def test_single_rare_category_does_not_show_drift():
    col = detect_one(["a"] * 100, ["a"] * 99 + ["b"])["columns"]["col"]
    assert col["drift"] is False
    assert col["new_categories"] == ["b"]


@pytest.mark.parametrize(
    "ref, cur",
    [
        (["a", "b"], ["c", "d"]),
        ([f"ref-{i}" for i in range(50)], [f"cur-{i}" for i in range(50)]),
    ],
)
def test_too_few_rows_per_category_is_skipped(ref, cur):
    result = detect_one(ref, cur)
    assert result["columns"] == {}
    assert result["skipped_columns"]["col"] == "too few rows per category"


def test_constant_category_shows_no_drift():
    col = detect_one(["a"] * 3, ["a"] * 4)["columns"]["col"]
    assert col["drift"] is False
    assert col["p_value"] == 1.0


@pytest.mark.parametrize("empty", [[None] * 50, [np.nan] * 50])
@pytest.mark.parametrize("empty_side", ["reference", "current"])
def test_all_missing_category_column_shows_missingness_drift(empty, empty_side):
    filled = ["a"] * 50
    pair = (empty, filled) if empty_side == "reference" else (filled, empty)
    col = detect_one(*pair)["columns"]["col"]
    assert col["test"] == "missingness"
    assert col["drift"] is True


@pytest.mark.parametrize("empty_side", ["reference", "current"])
def test_zero_row_column_is_skipped(empty_side):
    filled = ["a"] * 50
    pair = ([], filled) if empty_side == "reference" else (filled, [])
    result = detect_one(*pair)
    assert result["skipped_columns"]["col"] == "no non-missing values"


def test_missing_values_are_not_a_category():
    col = detect_one(["a", "b"] * 50, ["a", "b"] * 50 + [None] * 100)
    col = col["columns"]["col"]
    # Missing values are not a category, but the missingness jump is drift.
    assert col["new_categories"] == []
    assert col["missingness"]["drift"] is True
    assert col["drift"] is True
    assert col["current_count"] == 100


@pytest.mark.parametrize("dtype", ["bool", "boolean", "object", "category"])
def test_boolean_columns_use_chi_square(dtype):
    ref = pd.Series([True] * 90 + [False] * 10, dtype=dtype)
    cur = pd.Series([True] * 50 + [False] * 50, dtype=dtype)
    col = detect_one(ref, cur)["columns"]["col"]
    assert col["test"] == "chi_square"
    assert col["drift"] is True


def test_boolean_column_with_gaps_matches_plain_boolean():
    col = detect_one([True, False] * 50, [True, False, None] * 50)
    col = col["columns"]["col"]
    assert col["new_categories"] == []
    assert col["missingness"]["drift"] is True
    assert col["drift"] is True


def test_unused_category_levels_are_ignored():
    dtype = pd.CategoricalDtype(["a", "b", "unused"])
    ref = pd.Series(["a", "b"] * 50, dtype=dtype)
    cur = pd.Series(["b", "a"] * 50, dtype=dtype)
    col = detect_one(ref, cur)["columns"]["col"]
    assert col["drift"] is False
    assert col["missing_categories"] == []


def test_different_column_types_are_skipped():
    result = detect_one([1, 2] * 50, ["a", "b"] * 50)
    assert result["skipped_columns"]["col"] == "column types do not match"


def test_datetime_columns_are_skipped():
    dates = pd.date_range("2026-01-01", periods=50)
    result = detect_one(dates, dates)
    assert result["skipped_columns"]["col"] == "unsupported column type"


def test_category_result_is_json_serializable():
    result = detect_one(["a"] * 50 + ["b"] * 50, ["a"] * 50 + ["c"] * 50)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_cli_drift_json(tmp_path):
    rng = np.random.default_rng(1)
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"
    pd.DataFrame({"x": rng.normal(0, 1, 100)}).to_csv(ref, index=False)
    pd.DataFrame({"x": rng.normal(5, 1, 100)}).to_csv(cur, index=False)
    out = tmp_path / "drift.json"
    runner = CliRunner()
    res = runner.invoke(app, ["drift", str(ref), str(cur), "--json", str(out)])
    assert res.exit_code == 0, res.output
    data = json.loads(out.read_text())
    assert data["columns"]["x"]["drift"] is True


def test_cli_drift_shows_both_tests(tmp_path):
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"
    pd.DataFrame({"x": range(100), "plan": ["free", "pro"] * 50}).to_csv(ref, index=False)
    pd.DataFrame({"x": range(100), "plan": ["free"] * 100}).to_csv(cur, index=False)
    res = CliRunner().invoke(app, ["drift", str(ref), str(cur)])
    assert res.exit_code == 0, res.output
    assert "KS" in res.output
    assert "Chi-square" in res.output


def test_cli_fail_on_drift_returns_nonzero(tmp_path):
    rng = np.random.default_rng(42)
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"

    pd.DataFrame({"x": rng.normal(0, 1, 200)}).to_csv(ref, index=False)
    pd.DataFrame({"x": rng.normal(50, 1, 200)}).to_csv(cur, index=False)

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["drift", str(ref), str(cur), "--fail-on-drift"],
    )

    assert res.exit_code == 1, res.output


def test_cli_fail_on_drift_returns_zero_without_drift(tmp_path):
    rng = np.random.default_rng(42)
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"

    df = pd.DataFrame({"x": rng.normal(30, 5, 200)})
    df.to_csv(ref, index=False)
    df.to_csv(cur, index=False)

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["drift", str(ref), str(cur), "--fail-on-drift"],
    )

    assert res.exit_code == 0, res.output


@pytest.fixture
def wide_tables():
    """20 columns that did not change and one, "shifted", that did."""
    rng = np.random.default_rng(0)
    names = [f"c{i}" for i in range(20)]
    ref = pd.DataFrame(rng.normal(size=(200, 20)), columns=names)
    cur = pd.DataFrame(rng.normal(size=(200, 20)), columns=names)
    ref["shifted"] = rng.normal(0, 1, 200)
    cur["shifted"] = rng.normal(2, 1, 200)
    return ref, cur


def drifted_columns(result):
    return [name for name, col in result["columns"].items() if col["drift"]]


def test_benjamini_hochberg_keeps_order_and_never_reverses_ranks():
    adjusted = _benjamini_hochberg([0.031, 0.5, 0.01, 0.03])
    assert adjusted == pytest.approx([0.124 / 3, 0.5, 0.04, 0.124 / 3])
    assert len(_benjamini_hochberg([])) == 0


def test_correction_removes_false_alarms_but_keeps_real_drift(wide_tables):
    plain = DriftDetector(*wide_tables).detect()
    corrected = DriftDetector(*wide_tables, correction="bh").detect()

    assert len(drifted_columns(plain)) > 1
    assert drifted_columns(corrected) == ["shifted"]
    assert corrected["summary"]["drifted_columns"] == 1
    for name, col in corrected["columns"].items():
        assert col["p_value"] == plain["columns"][name]["p_value"]
        assert col["adjusted_p_value"] >= col["p_value"]


def test_no_correction_by_default(wide_tables):
    result = DriftDetector(*wide_tables).detect()
    assert result["correction"] == "none"
    assert all("adjusted_p_value" not in col for col in result["columns"].values())


def test_invalid_correction_raises():
    df = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="correction"):
        DriftDetector(df, df, correction="abc")


def test_cli_correction_stops_a_false_failure(tmp_path, wide_tables):
    ref, cur = (table.drop(columns="shifted") for table in wide_tables)
    ref.to_csv(tmp_path / "ref.csv", index=False)
    cur.to_csv(tmp_path / "cur.csv", index=False)
    command = [
        "drift",
        str(tmp_path / "ref.csv"),
        str(tmp_path / "cur.csv"),
        "--fail-on-drift",
    ]

    plain = CliRunner().invoke(app, command)
    corrected = CliRunner().invoke(app, command + ["--correction", "bh"])

    assert plain.exit_code == 1, plain.output
    assert corrected.exit_code == 0, corrected.output


def test_correction_covers_missing_value_tests(wide_tables):
    ref, cur = wide_tables
    ref.loc[:9, "c0"] = np.nan  # 5% missing, then 10.5%: a chance-sized gap
    cur.loc[:20, "c0"] = np.nan
    cur.loc[:99, "c1"] = np.nan  # 0% missing, then 50%: a real jump
    plain = DriftDetector(ref, cur).detect()["columns"]
    corrected = DriftDetector(ref, cur, correction="bh").detect()["columns"]

    assert plain["c0"]["missingness"]["drift"] is True
    assert corrected["c0"]["missingness"]["drift"] is False
    assert corrected["c0"]["drift"] is False
    assert corrected["c1"]["missingness"]["drift"] is True
    assert corrected["c1"]["drift"] is True


def test_correction_keeps_all_missing_column():
    ref = pd.DataFrame({"gone": [1.0] * 50, "empty": [np.nan] * 50})
    cur = pd.DataFrame({"gone": [np.nan] * 50, "empty": [np.nan] * 50})
    columns = DriftDetector(ref, cur, correction="bh").detect()["columns"]
    assert columns["gone"]["drift"] is True
    assert columns["empty"]["drift"] is False
    assert columns["empty"]["adjusted_p_value"] == 1.0


def test_increased_missingness_shows_drift_when_values_are_stable():
    ref = [1.0, 2.0] * 50
    cur = [1.0, 2.0] * 25 + [np.nan] * 50
    col = detect_one(ref, cur)["columns"]["col"]
    assert col["drift"] is True
    assert col["missingness"] == {
        "reference_missing_count": 0,
        "current_missing_count": 50,
        "reference_missing_rate": 0.0,
        "current_missing_rate": 0.5,
        "chi2_statistic": 66.666667,
        "p_value": 0.0,
        "drift": True,
    }


def test_stable_missingness_shows_no_drift():
    values = [1.0, 2.0] * 40 + [np.nan] * 20
    col = detect_one(values, values)["columns"]["col"]
    assert col["drift"] is False
    assert col["missingness"]["reference_missing_rate"] == 0.2
    assert col["missingness"]["current_missing_rate"] == 0.2
    assert col["missingness"]["drift"] is False


def test_all_missing_current_column_shows_missingness_drift():
    result = detect_one([1.0] * 50, [np.nan] * 50)
    col = result["columns"]["col"]
    assert col["test"] == "missingness"
    assert col["drift"] is True
    assert col["missingness"]["current_missing_rate"] == 1.0
    assert result["summary"]["drift_detected"] is True


def test_all_missing_on_both_sides_shows_no_drift():
    col = detect_one([np.nan] * 50, [np.nan] * 50)["columns"]["col"]
    assert col["test"] == "missingness"
    assert col["drift"] is False
    assert col["missingness"]["p_value"] == 1.0


def test_cli_drift_shows_missingness(tmp_path):
    ref = tmp_path / "ref.csv"
    cur = tmp_path / "cur.csv"
    pd.DataFrame({"x": [1.0, 2.0] * 50}).to_csv(ref, index=False)
    pd.DataFrame({"x": [1.0, 2.0] * 25 + [np.nan] * 50}).to_csv(cur, index=False)
    res = CliRunner().invoke(app, ["drift", str(ref), str(cur)])
    assert res.exit_code == 0, res.output
    assert "YES" in res.output
