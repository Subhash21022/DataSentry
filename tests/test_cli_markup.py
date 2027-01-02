import json

import pandas as pd
from typer.testing import CliRunner

from datasentry.cli import app

runner = CliRunner()


def test_profile_preserves_brackets_in_columns_values_and_suggestions(tmp_path):
    csv_path = tmp_path / "units.csv"
    csv_path.write_text(
        "price [usd],price [eur],speed [/s],label\n"
        "10,9,5,tag [/s]\n"
        "20,18,6,item [a]\n"
        "30,27,,\n",
        encoding="utf-8",
    )

    res = runner.invoke(app, ["profile", str(csv_path)], env={"COLUMNS": "200"})

    assert res.exit_code == 0, res.output
    assert "price [usd]" in res.output
    assert "price [eur]" in res.output
    assert "speed [/s]" in res.output
    assert "tag [/s]" in res.output
    assert "item [a]" in res.output


def test_profile_preserves_brackets_in_high_missing_suggestion(tmp_path):
    csv_path = tmp_path / "missing.csv"
    csv_path.write_text(
        "id,speed [/s]\n"
        "1,\n"
        "2,\n"
        "3,5\n",
        encoding="utf-8",
    )

    res = runner.invoke(app, ["profile", str(csv_path)], env={"COLUMNS": "200"})

    assert res.exit_code == 0, res.output
    assert "Column 'speed [/s]'" in res.output


def test_validate_preserves_brackets_in_description_and_default_column(tmp_path):
    csv_path = tmp_path / "codes [raw].csv"
    csv_path.write_text("code [/s]\nabc\ndef\n", encoding="utf-8")
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            [
                {
                    "type": "regex",
                    "column": "code [/s]",
                    "pattern": "^[a-z]+$",
                    "description": "code matches ^[a-z]+$",
                }
            ]
        ),
        encoding="utf-8",
    )

    res = runner.invoke(
        app,
        ["validate", str(csv_path), "-r", str(rules_path)],
        env={"COLUMNS": "200"},
    )
    assert res.exit_code == 0, res.output
    assert "code matches ^[a-z]+$" in res.output

    default_res = runner.invoke(app, ["validate", str(csv_path)], env={"COLUMNS": "200"})
    assert default_res.exit_code == 0, default_res.output
    assert "code [/s]" in default_res.output


def test_detect_anomalies_preserves_brackets_in_feature_and_snapshot(tmp_path):
    csv_path = tmp_path / "anomalies.csv"
    pd.DataFrame(
        {
            "speed [/s]": [10, 11] * 10 + [500],
            "note [raw]": ["ok [a]"] * 20 + ["bad [/s]"],
        }
    ).to_csv(csv_path, index=False)

    res = runner.invoke(
        app,
        ["detect-anomalies", str(csv_path), "--algorithm", "zscore"],
        env={"COLUMNS": "200"},
    )

    assert res.exit_code == 0, res.output
    assert "speed [/s]" in res.output
    assert "bad [/s]" in res.output


def test_drift_preserves_brackets_in_tested_and_skipped_columns(tmp_path):
    ref_path = tmp_path / "ref.csv"
    cur_path = tmp_path / "cur.csv"
    pd.DataFrame(
        {
            "speed [/s]": [1, 2, 3, 4] * 10,
            "price [usd]": [10, 20, 30, 40] * 10,
        }
    ).to_csv(ref_path, index=False)
    pd.DataFrame(
        {
            "speed [/s]": [1, 2, 3, 4] * 10,
            "extra [/x]": [5, 6, 7, 8] * 10,
        }
    ).to_csv(cur_path, index=False)

    res = runner.invoke(app, ["drift", str(ref_path), str(cur_path)], env={"COLUMNS": "200"})

    assert res.exit_code == 0, res.output
    assert "speed [/s]" in res.output
    assert "Skipped 'price [usd]'" in res.output
    assert "Skipped 'extra [/x]'" in res.output
