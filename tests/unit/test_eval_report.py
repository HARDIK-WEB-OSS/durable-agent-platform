import pytest

from dap.evals.report import ALL, Result, build_report, markdown, report_row


def result(
    outcome: str, usd: float = 0.01, s: float | None = 10.0, dataset: str = "gsm8k"
) -> Result:
    return Result("strong", dataset, outcome, usd, usd, s, 5, 20)


def test_errors_are_counted_but_excluded_from_accuracy_cost_and_latency() -> None:
    row = report_row(
        "strong",
        "gsm8k",
        [result("correct"), result("incorrect", s=30.0), result("error", 9.0, 999.0)],
    )
    assert (row.n, row.errors) == (2, 1)
    assert row.accuracy == 0.5
    assert row.shadow_per_task == pytest.approx(0.01)
    assert row.shadow_per_correct == pytest.approx(0.02)
    assert row.p50_s == pytest.approx(20.0)
    assert row.reasoning_share == pytest.approx(0.25)


def test_no_correct_answers_has_no_cost_per_correct() -> None:
    assert report_row("a", "f", [result("incorrect")]).shadow_per_correct is None


def test_report_has_a_row_per_family_and_a_total() -> None:
    rows = build_report(
        [result("correct"), result("incorrect", dataset="mbpp")], ["strong", "cheap"]
    )
    assert [(r.arm, r.family) for r in rows] == [
        ("strong", "gsm8k"),
        ("strong", "mbpp"),
        ("strong", ALL),
    ]
    assert markdown(rows).count("\n") == 4
