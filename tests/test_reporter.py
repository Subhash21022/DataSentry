import pandas as pd
import pytest

from datasentry.core.profiler import DataProfiler
from datasentry.core.reporter import generate_html_report


@pytest.mark.parametrize(
    "grade, expected_selector",
    [
        ("A+", r".score-A\+"),
        ("A", ".score-A"),
        ("B", ".score-B"),
        ("C", ".score-C"),
        ("D", ".score-D"),
        ("F", ".score-F"),
    ],
)
def test_html_report_styles_every_grade(tmp_path, grade, expected_selector):
    out = tmp_path / "report.html"
    profile_data = {
        "summary": {
            "row_count": 1,
            "column_count": 1,
            "duplicate_rows": 0,
            "total_missing_cells": 0,
        },
        "quality_score": {"score": 85.0, "grade": grade, "pillars": {}},
        "columns": {},
        "cleaning_suggestions": [],
    }

    generate_html_report(profile_data, str(out))
    html = out.read_text(encoding="utf-8")

    assert f'class="score-circle score-{grade}"' in html
    assert expected_selector in html


def test_html_report_styles_profiler_d_and_a_plus_grades(tmp_path):
    low_df = pd.DataFrame({"price": [-1, -1, -1, -2], "b": [None, None, None, 1]})
    low_profile = DataProfiler(low_df).run_profile()
    assert low_profile["quality_score"]["grade"] == "D"

    low_out = tmp_path / "low.html"
    generate_html_report(low_profile, str(low_out))
    low_html = low_out.read_text(encoding="utf-8")
    assert 'class="score-circle score-D"' in low_html
    assert ".score-D {" in low_html

    empty_df = pd.DataFrame(columns=["a", "b"])
    empty_profile = DataProfiler(empty_df).run_profile()
    assert empty_profile["quality_score"]["grade"] == "A+"

    empty_out = tmp_path / "empty.html"
    generate_html_report(empty_profile, str(empty_out))
    empty_html = empty_out.read_text(encoding="utf-8")
    assert 'class="score-circle score-A+"' in empty_html
    assert r".score-A\+ {" in empty_html
