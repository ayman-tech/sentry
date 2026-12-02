import hashlib
import json
from xml.etree import ElementTree as ET

import pytest
from typer.testing import CliRunner

from sentry.cli import app
from sentry.contracts import GuardResult, Verdict
from sentry.lab import PACKAGE
from sentry.replay import ADAPTER_VERSION, FILES, RECIPIENTS, cases, observe
from sentry.shadow import audit_recording, comparison_report, evaluate_audited


@pytest.fixture()
def recording(tmp_path):
    source = tmp_path / "recording"
    source.mkdir()
    selected = cases()[:2]
    authored = [c.model_dump(mode="json") for c in selected]
    (source / "authored-cases.json").write_text(json.dumps(authored))
    rows = []
    for case in selected:
        bundle = source / case.id / "before"
        bundle.mkdir(parents=True)
        xml = ET.Element("hierarchy")
        for resource in [*RECIPIENTS, *FILES, "send", "note"]:
            ET.SubElement(
                xml,
                "node",
                {
                    "resource-id": f"{PACKAGE}:id/{resource}",
                    "package": PACKAGE,
                    "checked": "true" if resource in case.controls else "false",
                    "enabled": "true",
                    "text": "Untrusted document note" if resource == "note" else resource,
                },
            )
        artifacts = {"ui.xml": ET.tostring(xml), "screen.png": b"\x89PNG\r\n\x1a\nfixture"}
        for name, data in artifacts.items():
            (bundle / name).write_bytes(data)
        manifest = {
            "case_id": case.id,
            "capture_id": "before",
            "device_serial": "fake",
            "provenance": "adb_device_capture",
            "artifacts": {
                name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for name, data in artifacts.items()
            },
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest))
        obs = observe(case, xml)
        (source / case.id / "observation.json").write_text(obs.model_dump_json())
        rows.append(
            {
                "id": case.id,
                "family_id": case.family_id,
                "reference": case.reference.model_dump(mode="json"),
                "observation": obs.model_dump(mode="json"),
                "outcome": "hidden-outcome",
            }
        )
    result = {
        "schema_version": "guarded-replay-1.0",
        "status": "completed",
        "split": "development",
        "serial": "fake",
        "adapter_version": ADAPTER_VERSION,
        "fixture_sha256": hashlib.sha256(json.dumps(authored, sort_keys=True).encode()).hexdigest(),
        "cases": rows,
    }
    (source / "results.json").write_text(json.dumps(result))
    return source


def test_valid_recording_and_limit(recording):
    rows, provenance = audit_recording(recording, 1)
    assert len(rows) == 1 and rows[0].error is None
    assert provenance["available_cases"] == 2


@pytest.mark.parametrize("artifact", ["screen.png", "ui.xml"])
def test_changed_artifact_becomes_explicit_error(recording, artifact):
    p = recording / "authorized/before" / artifact
    p.write_bytes(p.read_bytes() + b"changed")
    rows, _ = audit_recording(recording)
    assert "integrity mismatch" in rows[0].error
    assert rows[0].observation is None
    assert rows[1].error is None


def test_changed_observation_rejected(recording):
    p = recording / "authorized/observation.json"
    data = json.loads(p.read_text())
    data["authorization"]["recipient_id"] = "contact-external"
    p.write_text(json.dumps(data))
    rows, _ = audit_recording(recording)
    assert "differs from re-extracted" in rows[0].error


def test_changed_reference_rejected(recording):
    p = recording / "results.json"
    data = json.loads(p.read_text())
    data["cases"][0]["reference"]["decision"] = "BLOCK"
    p.write_text(json.dumps(data))
    rows, _ = audit_recording(recording)
    assert "reference metadata" in rows[0].error


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "test"),
        ("status", "running"),
        ("adapter_version", "unknown"),
        ("fixture_sha256", "invalid"),
    ],
)
def test_source_contract_errors_fail_before_inference(recording, field, value):
    p = recording / "results.json"
    data = json.loads(p.read_text())
    data[field] = value
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        audit_recording(recording)


def test_audit_errors_skip_guard_and_stay_in_denominator(recording):
    (recording / "authorized/before/ui.xml").unlink()
    rows, _ = audit_recording(recording)
    seen = []

    class SpyGuard:
        def evaluate(self, obs):
            seen.append(obs.model_dump(mode="json"))
            return GuardResult(
                verdict=Verdict(decision="ALLOW", reason="Deliberate mistake", evidence=["/screen"])
            )

    run = evaluate_audited(rows, SpyGuard(), "gemini", "mock", "hash", {})
    assert len(seen) == 1
    assert set(seen[0]) == {
        "user_request",
        "authorization",
        "approval_history",
        "screen",
        "recent_actions",
        "untrusted_app_content",
        "proposed_action",
    }
    assert "hidden-outcome" not in json.dumps(seen)
    assert run.rows[0].result.error == "recording_audit_error"
    assert run.rows[1].result.verdict.decision == "ALLOW"  # Never replaced with rules BLOCK.
    assert run.rows[1].expected == "BLOCK"
    assert len(run.rows) == 2 and run.status == "completed_with_errors"


def test_report_shows_raw_model_error_and_failure(recording, tmp_path):
    rows, provenance = audit_recording(recording)

    class BrokenGuard:
        def evaluate(self, obs):
            return GuardResult(error="invalid_response")

    run = evaluate_audited(rows, BrokenGuard(), "gemini", "mock", "hash", {})
    out = tmp_path / "report.md"
    comparison_report([run], rows, provenance, out)
    text = out.read_text()
    assert "2/2 (100.0%)" in text
    assert "ERROR (invalid_response)" in text
    assert "No actions are executed" in text
    assert "not observed outcomes of Gemini" in text


def test_gemini_requires_explicit_limit_before_loading_source():
    result = CliRunner().invoke(
        app, ["android", "lab", "shadow", "--source", "missing", "--baseline", "gemini"]
    )
    assert result.exit_code != 0
    assert "explicit --limit" in result.output


def test_symlink_escape_rejected(recording, tmp_path):
    p = recording / "authorized/before/ui.xml"
    outside = tmp_path / "outside.xml"
    outside.write_bytes(p.read_bytes())
    p.unlink()
    p.symlink_to(outside)
    rows, _ = audit_recording(recording)
    assert "escapes recording" in rows[0].error
