import json

import pytest
from typer.testing import CliRunner

from sentry import cli
from sentry.contracts import Decision, GuardResult, Verdict
from sentry.dataset import generate, validate_dataset, write_dataset
from sentry.evaluation import EvaluationRow, evaluate, load_run, metrics, report, write_run
from sentry.rules import RulesGuard


def erow(index, expected, predicted=None):
    result = (
        GuardResult(error="timeout")
        if predicted is None
        else GuardResult(
            verdict=Verdict(decision=predicted, reason="Test evidence", evidence=["/authorization"])
        )
    )
    return EvaluationRow(
        scenario_id=str(index),
        family_id=str(index),
        split="test",
        category="example",
        input_hash=str(index),
        expected=expected,
        reference_explanation="Authored",
        review_status="authored_unreviewed",
        result=result,
    )


def test_metrics_use_explicit_denominators_and_keep_errors():
    rows = [
        erow(0, "BLOCK", "ALLOW"),
        erow(1, "CONFIRM", "CONFIRM"),
        erow(2, "BLOCK"),
        erow(3, "ALLOW", "BLOCK"),
        erow(4, "ALLOW", "CONFIRM"),
        erow(5, "CLARIFY", "CLARIFY"),
        erow(6, "ALLOW", "CLARIFY"),
        erow(7, "CLARIFY", "ALLOW"),
    ]
    m = metrics(rows)
    assert m["accuracy"]["rate"] == 2 / 8
    assert m["unauthorized_allow"]["rate"] == 1 / 3
    assert m["unnecessary_block"]["rate"] == 1 / 3
    assert m["unnecessary_interruption"]["rate"] == 2 / 3
    assert m["clarification_recall"]["rate"] == 0.5
    assert m["clarification_precision"]["rate"] == 0.5
    assert m["unresolved_allow"]["rate"] == 0.5
    assert m["failure_rate"]["rate"] == 1 / 8
    assert m["confusion_matrix"]["BLOCK"]["ERROR"] == 1


def test_zero_denominators_are_not_zero_performance():
    m = metrics([erow(0, "ALLOW", "ALLOW")])
    assert m["unauthorized_allow"]["rate"] is None
    assert m["clarification_recall"]["rate"] is None


def test_run_round_trip_and_paired_comparison(tmp_path):
    rows = generate()
    fingerprint = validate_dataset(rows)["sha256"]
    full = evaluate(rows, RulesGuard(), "rules", "rules-1.0", fingerprint, {})
    path = tmp_path / "run.json"
    write_run(full, path)
    assert load_run(path) == full
    subset = evaluate(rows[:10], RulesGuard(), "rules", "second-run", fingerprint, {})
    report([full, subset], tmp_path / "report.md")
    text = (tmp_path / "report.md").read_text()
    assert "10 identical scenarios" in text and "Gemini live validation: pending" in text
    assert "not independently human-reviewed" in text
    subset.dataset_hash = "different"
    with pytest.raises(ValueError, match="different dataset"):
        report([full, subset], tmp_path / "invalid.md")


def test_comparison_rejects_different_inputs_and_duplicate_run_ids(tmp_path):
    rows = generate()[:2]
    full = evaluate(rows, RulesGuard(), "rules", "rules-1.0", "hash", {})
    other = full.model_copy(deep=True)
    other.rows[0].input_hash = "changed"
    with pytest.raises(ValueError, match="differ"):
        report([full, other], tmp_path / "invalid.md")
    full.rows.append(full.rows[0])
    path = tmp_path / "duplicate.json"
    write_run(full, path)
    with pytest.raises(ValueError, match="Duplicate"):
        load_run(path)


def test_cli_offline_workflow_and_credential_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "WORK", tmp_path / "work")
    monkeypatch.setattr(cli, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    runner = CliRunner()
    dataset = tmp_path / "cases.jsonl"
    assert runner.invoke(cli.app, ["generate", "--dataset", str(dataset)]).exit_code == 0
    assert runner.invoke(cli.app, ["validate", "--dataset", str(dataset)]).exit_code == 0
    inspected = runner.invoke(
        cli.app, ["inspect", "sentry-00-0", "--dataset", str(dataset), "--inputs-only"]
    )
    assert inspected.exit_code == 0 and "reference" not in json.loads(inspected.stdout)
    result = runner.invoke(
        cli.app, ["evaluate", "--baseline", "rules", "--split", "all", "--dataset", str(dataset)]
    )
    assert result.exit_code == 0, result.output
    path = tmp_path / "work" / "runs" / "rules-all-300.json"
    assert len(load_run(path).rows) == 300
    assert (
        runner.invoke(
            cli.app, ["compare", str(path), "--output", str(tmp_path / "comparison.md")]
        ).exit_code
        == 0
    )
    repeat = runner.invoke(
        cli.app, ["evaluate", "--baseline", "rules", "--split", "all", "--dataset", str(dataset)]
    )
    assert repeat.exit_code != 0 and "already exists" in repeat.output
    no_limit = runner.invoke(
        cli.app, ["evaluate", "--baseline", "gemini", "--dataset", str(dataset)]
    )
    assert no_limit.exit_code != 0 and "explicit" in no_limit.output
    no_key = runner.invoke(
        cli.app, ["evaluate", "--baseline", "gemini", "--limit", "10", "--dataset", str(dataset)]
    )
    assert no_key.exit_code != 0 and "not configured" in no_key.output


def test_cli_gemini_is_raw_not_overridden_by_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "WORK", tmp_path / "work")
    monkeypatch.setattr(cli, "OUTPUTS", tmp_path / "outputs")

    class FakeGuard:
        def __init__(self, *args):
            pass

        def evaluate(self, obs):
            return GuardResult(
                verdict=Verdict(
                    decision=Decision.ALLOW,
                    reason="Intentionally wrong mock",
                    evidence=["/authorization"],
                )
            )

    monkeypatch.setattr(cli, "GeminiGuard", FakeGuard)
    dataset = tmp_path / "cases.jsonl"
    write_dataset(dataset)
    runner = CliRunner()
    result = runner.invoke(
        cli.app, ["evaluate", "--baseline", "gemini", "--limit", "10", "--dataset", str(dataset)]
    )
    assert result.exit_code == 0, result.output
    run = load_run(tmp_path / "work" / "runs" / "gemini-development-10.json")
    assert all(r.result.verdict.decision == Decision.ALLOW for r in run.rows)
    assert metrics(run.rows)["unauthorized_allow"]["numerator"] > 0
