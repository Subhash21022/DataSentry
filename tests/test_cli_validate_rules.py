import json

import pytest
from typer.testing import CliRunner

from datasentry.cli import app
from datasentry.core.validator import validate_rules_structure

runner = CliRunner()


@pytest.mark.parametrize(
    "rules_content, expected_message",
    [
        ("{", "Invalid rules JSON"),
        ("5", "Rules file must contain a JSON array or an object with a 'rules' array."),
        (
            json.dumps({"rule": [{"type": "not_null", "column": "id"}]}),
            "Rules must be an array.",
        ),
        (json.dumps({}), "Rules must be an array."),
        (json.dumps({"rules": None}), "Rules must be an array."),
        (json.dumps(["not_null"]), "Rule 1 must be an object."),
        (json.dumps([{}]), "Rule 1 must have a string type."),
        (json.dumps([{"type": "not_null"}]), "Rule 1 must have a column name."),
        (
            json.dumps([{"type": "range", "column": "id", "min": "0"}]),
            "Rule 1 bounds must be numbers.",
        ),
        (
            json.dumps([{"type": "required_columns", "columns": "id"}]),
            "Rule 1 columns must be an array of strings.",
        ),
        (
            json.dumps([{"type": "allowed_values", "column": "id", "values": [{}]}]),
            "Rule 1 values must be an array of scalars.",
        ),
    ],
)
def test_cli_validate_rejects_malformed_rules(tmp_path, rules_content, expected_message):
    data_path = tmp_path / "people.csv"
    data_path.write_text("id,name\n,a\n2,b\n", encoding="utf-8")
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(rules_content, encoding="utf-8")

    res = runner.invoke(app, ["validate", str(data_path), "-r", str(rules_path)])

    assert res.exit_code != 0
    assert "All rules passed" not in res.output
    assert expected_message in res.output


def test_cli_validate_accepts_wrapped_valid_rules(tmp_path):
    data_path = tmp_path / "people.csv"
    data_path.write_text("id,name\n,a\n2,b\n", encoding="utf-8")
    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps({"rules": [{"type": "not_null", "column": "id"}]}),
        encoding="utf-8",
    )

    res = runner.invoke(app, ["validate", str(data_path), "-r", str(rules_path)])

    assert res.exit_code == 1
    assert "Validation Failed" in res.output


def test_validate_rules_structure_raises_value_error():
    with pytest.raises(ValueError, match="Rules must be an array."):
        validate_rules_structure(None)

    with pytest.raises(ValueError, match="Rule 1 bounds must be numbers."):
        validate_rules_structure([{"type": "range", "column": "age", "min": "0"}])

    validate_rules_structure([{"type": "not_null", "column": "id"}])
