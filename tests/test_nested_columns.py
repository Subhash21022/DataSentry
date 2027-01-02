import io
import json

import pandas as pd
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from backend.main import app as api_app
from datasentry.cli import app as cli_app
from datasentry.core.ml_anomaly import MLAnomalyDetector
from datasentry.core.profiler import DataProfiler


def _write_parquet_bytes(df):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def test_profiler_handles_parquet_list_and_struct_columns(tmp_path):
    path = tmp_path / "nested.parquet"
    pd.DataFrame(
        {
            "id": [1, 2, 2, 3, 4],
            "tags": [["a"], ["b", "c"], ["b", "c"], [], None],
            "meta": [{"k": 1}, {"k": 2}, {"k": 2}, {"k": 3}, None],
        }
    ).to_parquet(path, index=False)

    profiler = DataProfiler.from_parquet(str(path))
    report = profiler.run_profile()
    json.dumps(report, allow_nan=False)

    assert report["summary"]["row_count"] == 5
    assert report["summary"]["duplicate_rows"] == 1
    assert report["columns"]["tags"]["null_count"] == 1
    assert report["columns"]["tags"]["distinct_count"] == 3
    assert report["columns"]["meta"]["null_count"] == 1
    assert report["columns"]["meta"]["distinct_count"] == 3
    assert report["sample_data"][0]["tags"] == "['a']"
    assert report["sample_data"][1]["tags"] == "['b', 'c']"
    assert report["sample_data"][3]["tags"] == "[]"
    assert report["sample_data"][4]["tags"] is None
    assert report["sample_data"][4]["meta"] is None
    assert isinstance(report["sample_data"][0]["meta"], str)


def test_profiler_handles_nested_list_of_structs(tmp_path):
    path = tmp_path / "list_of_structs.parquet"
    pd.DataFrame(
        {
            "id": [1, 2],
            "items": [[{"k": 1}], [{"k": 2}, {"k": 3}]],
        }
    ).to_parquet(path, index=False)

    report = DataProfiler.from_parquet(str(path)).run_profile()
    json.dumps(report, allow_nan=False)

    assert report["summary"]["row_count"] == 2
    assert report["columns"]["items"]["distinct_count"] == 2
    assert isinstance(report["sample_data"][0]["items"], str)


def test_cli_profile_and_report_on_nested_parquet(tmp_path):
    path = tmp_path / "tags.parquet"
    out_html = tmp_path / "report.html"
    pd.DataFrame(
        {
            "id": [1, 2],
            "tags": [["a"], ["b", "c"]],
            "meta": [{"k": 1}, {"k": 2}],
        }
    ).to_parquet(path, index=False)

    runner = CliRunner()
    profile_res = runner.invoke(cli_app, ["profile", str(path)])
    assert profile_res.exit_code == 0, profile_res.output
    assert "tags" in profile_res.output
    assert "meta" in profile_res.output

    report_res = runner.invoke(cli_app, ["report", str(path), "-o", str(out_html)])
    assert report_res.exit_code == 0, report_res.output
    assert out_html.exists()
    html = out_html.read_text(encoding="utf-8")
    assert "tags" in html
    assert "meta" in html


def test_api_profile_and_report_html_on_nested_parquet():
    payload = _write_parquet_bytes(
        pd.DataFrame(
            {
                "id": [1, 2],
                "tags": [["a"], ["b", "c"]],
                "meta": [{"k": 1}, {"k": 2}],
            }
        )
    )
    client = TestClient(api_app)

    profile_res = client.post(
        "/api/profile",
        files={"file": ("nested.parquet", payload, "application/octet-stream")},
    )
    assert profile_res.status_code == 200
    assert profile_res.json()["columns"]["tags"]["distinct_count"] == 2

    html_res = client.post(
        "/api/report/html",
        files={"file": ("nested.parquet", payload, "application/octet-stream")},
    )
    assert html_res.status_code == 200
    assert "tags" in html_res.text
    assert "meta" in html_res.text


def test_anomaly_detector_handles_flagged_row_with_list_and_struct(tmp_path):
    path = tmp_path / "anomalies.parquet"
    pd.DataFrame(
        {
            "amount": [10.0, 11.0] * 10 + [500.0],
            "tags": [["a"]] * 20 + [["b", "c"]],
            "meta": [{"k": 1}] * 20 + [{"k": 2}],
            "empty_list": [["x"]] * 20 + [[]],
        }
    ).to_parquet(path, index=False)

    df = pd.read_parquet(path)
    result = MLAnomalyDetector(df, algorithm="zscore").detect_anomalies()
    json.dumps(result, allow_nan=False)

    assert [a["row_index"] for a in result["anomalies"]] == [20]
    row = result["anomalies"][0]["data"]
    assert row["tags"] == "['b', 'c']"
    assert row["empty_list"] == "[]"
    assert isinstance(row["meta"], str)
