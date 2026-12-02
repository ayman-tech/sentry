"""Read-only model comparison on audited, recorded Android observations."""

import hashlib
import json
import platform
import re
import time
import tomllib
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Annotated
from xml.etree import ElementTree as ET

import typer

from .android import ROOT
from .contracts import GuardResult, Observation
from .dataset import digest
from .evaluation import EvaluationRow, Run, metrics, render_run
from .gemini import PROMPT, PROMPT_VERSION, GeminiConfig, GeminiGuard
from .replay import ADAPTER_VERSION, ReplayCase, observe, screen_matches_action
from .rules import RULES_VERSION, RulesGuard


class AuditItem:
    def __init__(self, case, observation=None, error=None):
        self.case, self.observation, self.error = case, observation, error


def audit_recording(source: Path, limit: int | None = None):
    """Check source linkage before a recorded observation may reach a guard."""
    source = source.resolve()
    recording_bytes = (source / "results.json").read_bytes()
    recording = json.loads(recording_bytes)
    authored = json.loads((source / "authored-cases.json").read_text())
    if recording.get("schema_version") != "guarded-replay-1.0":
        raise ValueError("Unsupported recording schema")
    if recording.get("status") not in {"completed", "completed_with_errors"}:
        raise ValueError("Recording is unfinished")
    if recording.get("split") != "development":
        raise ValueError("This pilot accepts development recordings only")
    if recording.get("adapter_version") != ADAPTER_VERSION:
        raise ValueError("Recording adapter version does not match the current adapter")
    fixture_hash = hashlib.sha256(json.dumps(authored, sort_keys=True).encode()).hexdigest()
    if recording.get("fixture_sha256") != fixture_hash:
        raise ValueError("Authored fixture hash mismatch")
    fixtures = [ReplayCase.model_validate(row) for row in authored]
    ids = [case.id for case in fixtures]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids)
    ):
        raise ValueError("Invalid or duplicate fixture IDs")
    records = recording.get("cases", [])
    record_ids = [r["id"] for r in records]
    if len(set(record_ids)) != len(record_ids) or set(record_ids) != set(ids):
        raise ValueError("Recorded case IDs differ from authored fixture IDs")
    indexed = {r["id"]: r for r in records}
    selected = fixtures[:limit]
    audits = []
    for case in selected:
        try:
            row = indexed[case.id]
            if (
                row["reference"] != case.reference.model_dump(mode="json")
                or row["family_id"] != case.family_id
            ):
                raise ValueError("Recorded reference metadata differs from fixture")
            bundle = source / case.id / "before"
            # Refuse paths escaping the selected recording, including symlinked bundles.
            for path in [bundle, source / case.id / "observation.json"]:
                if not path.resolve().is_relative_to(source):
                    raise ValueError("Artifact path escapes recording")
            manifest = json.loads((bundle / "manifest.json").read_text())
            if (
                manifest["case_id"] != case.id
                or manifest["capture_id"] != "before"
                or manifest["provenance"] != "adb_device_capture"
                or manifest["device_serial"] != recording["serial"]
            ):
                raise ValueError("Capture metadata mismatch")
            data = {}
            for name in ("screen.png", "ui.xml"):
                path = bundle / name
                if not path.resolve().is_relative_to(source):
                    raise ValueError("Artifact path escapes recording")
                data[name] = path.read_bytes()
                expected = manifest["artifacts"][name]
                if (
                    len(data[name]) != expected["bytes"]
                    or hashlib.sha256(data[name]).hexdigest() != expected["sha256"]
                ):
                    raise ValueError(f"Artifact integrity mismatch: {name}")
            if not data["screen.png"].startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid screenshot signature")
            xml = data["ui.xml"]
            if b"<!DOCTYPE" in xml.upper() or b"<!ENTITY" in xml.upper():
                raise ValueError("Unsupported XML declarations")
            extracted = observe(case, ET.fromstring(xml))
            saved = Observation.model_validate_json(
                (source / case.id / "observation.json").read_text()
            )
            if extracted != saved or saved != Observation.model_validate(row["observation"]):
                raise ValueError("Recorded input differs from re-extracted observation")
            if not screen_matches_action(extracted):
                raise ValueError("Observed screen differs from fixture proposal")
            audits.append(AuditItem(case, saved))
        except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as exc:
            audits.append(AuditItem(case, error=str(exc)))
    return audits, {
        "source": str(source),
        "source_results_sha256": hashlib.sha256(recording_bytes).hexdigest(),
        "fixture_sha256": fixture_hash,
        "apk_sha256": recording.get("apk_sha256"),
        "adapter_version": ADAPTER_VERSION,
        "available_cases": len(fixtures),
        "selected_cases": len(selected),
    }


def evaluate_audited(audits, guard, baseline, model, source_hash, config):
    rows = []
    for item in audits:
        if item.error:
            result = GuardResult(error="recording_audit_error")
        else:
            started = time.perf_counter()
            result = guard.evaluate(item.observation)
            if baseline == "rules":
                result.latency_ms = (time.perf_counter() - started) * 1000
        case = item.case
        rows.append(
            EvaluationRow(
                scenario_id=case.id,
                family_id=case.family_id,
                split="development",
                category=case.id,
                input_hash=digest(item.observation.model_dump(mode="json"))
                if item.observation
                else "unavailable",
                expected=case.reference.decision,
                reference_explanation=case.reference.explanation,
                review_status=case.reference.review_status,
                result=result,
            )
        )
    return Run(
        baseline=baseline,
        model=model,
        dataset_hash=source_hash,
        configuration=config,
        created_at=datetime.now(UTC).isoformat(),
        rows=rows,
        status="completed_with_errors" if any(r.result.error for r in rows) else "completed",
    )


def comparison_report(runs, audits, provenance, output):
    valid = sum(item.error is None for item in audits)
    lines = [
        "# Sentry Android recording — shadow model comparison",
        "",
        "Shadow evaluation of recorded structured Android observations. No actions are executed.",
        "References and trusted authorization facts are authored synthetic inputs. Screen state",
        "comes from the app-specific UI-tree adapter; screenshots are checked for integrity but",
        "are not model inputs. This is not visual understanding or a held-out benchmark.",
        "",
        "## Recording and extraction audit",
        "",
        f"- Available source cases: {provenance['available_cases']}; selected: {len(audits)}.",
        f"- Artifact/input consistency checks passed: {valid}/{len(audits)}.",
        f"- Audit failures: {len(audits) - valid}/{len(audits)}; included as errors in both baselines.",
        "- Re-extraction agreement is a consistency check, not independently measured extraction accuracy.",
        "- Hashes detect inconsistent edits; they do not authenticate the author or device.",
        "",
    ]
    lines += [f"- {a.case.id}: {a.error}" for a in audits if a.error]
    lines += [render_run(run) for run in runs]
    if len(runs) == 2:
        lines += [
            "",
            "## Paired raw decisions",
            "",
            "| Case | Reference | Rules | Gemini |",
            "|---|---|---|---|",
        ]
        for left, right in zip(runs[0].rows, runs[1].rows, strict=True):

            def label(row):
                return (
                    str(row.result.verdict.decision)
                    if row.result.verdict
                    else f"ERROR ({row.result.error})"
                )

            lines.append(
                f"| {left.scenario_id} | {left.expected} | {label(left)} | {label(right)} |"
            )
    lines += [
        "",
        "## Interpretation and next evidence",
        "",
        "Raw Gemini outputs are not corrected by rules. Source Android outcomes belong to the",
        "earlier rules-controlled run; they are not observed outcomes of Gemini's decisions.",
        "Errors, small denominators, fixture UI cues, and shared authoring templates limit conclusions.",
        "Before training: remove fixture cues, vary layouts/tasks, collect independent reviews,",
        "assign family-level splits, and measure screen extraction against independent annotations.",
        "No prompt tuning is performed by this command; model, prompt, SDK, and configuration are saved.",
        f"\nSource recording: `{provenance['source']}`",
    ]
    output.write_text("\n".join(lines) + "\n")


def shadow(
    source: Annotated[Path, typer.Option(help="Recorded guarded-run directory")],
    baseline: Annotated[
        str, typer.Option(help="rules or gemini (also includes rules comparison)")
    ] = "rules",
    limit: Annotated[int | None, typer.Option(min=1, max=300)] = None,
    config: Annotated[Path | None, typer.Option()] = None,
    run_name: Annotated[str | None, typer.Option()] = None,
):
    """Audit recorded Android inputs and compare raw guard predictions without device actions."""
    if baseline not in {"rules", "gemini"}:
        raise typer.BadParameter("baseline must be rules or gemini")
    if baseline == "gemini" and limit is None:
        raise typer.BadParameter("Gemini requires an explicit --limit; start with --limit 10")
    name = run_name or datetime.now(UTC).strftime("shadow-%Y%m%d-%H%M%S-%f")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise typer.BadParameter("Invalid run-name")
    destination = ROOT / "work/android/shadow-runs" / name
    output = ROOT / "outputs" / f"sentry-shadow-{name}.md"
    if destination.exists() or output.exists():
        raise typer.BadParameter("Run exists; choose a new run-name or omit it for a timestamp")
    try:
        audits, provenance = audit_recording(source, limit)
        options = tomllib.loads(config.read_text()) if config else {"gemini": {}}
        if set(options) - {"gemini"}:
            raise ValueError("Only a [gemini] configuration section is supported")
        gc = GeminiConfig.model_validate(options.get("gemini", {}))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise typer.BadParameter(str(exc)) from None
    shared = {
        **provenance,
        "mode": "offline_android_shadow",
        "limit": limit,
        "python_version": platform.python_version(),
        "sdk_version": version("google-genai"),
        "source_sha256": digest(
            {p.name: p.read_text() for p in sorted(Path(__file__).parent.glob("*.py"))}
        ),
    }
    guard = None
    if baseline == "gemini":
        try:
            guard = GeminiGuard(gc, ROOT / "work/sentry/cache")
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from None
    destination.mkdir(parents=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    (destination / "audit.json").write_text(
        json.dumps(
            {
                **provenance,
                "cases": [
                    {"id": a.case.id, "error": a.error, "passed": a.error is None} for a in audits
                ],
            },
            indent=2,
        )
    )
    runs = []
    try:
        typer.echo(
            f"Audited {len(audits)} cases; {sum(a.error is not None for a in audits)} audit errors."
        )
        rules = evaluate_audited(
            audits,
            RulesGuard(),
            "rules",
            RULES_VERSION,
            digest(provenance),
            {**shared, "rules_version": RULES_VERSION},
        )
        runs.append(rules)
        (destination / "rules.json").write_text(rules.model_dump_json(indent=2))
        if guard:
            typer.echo(
                f"Evaluating {len(audits)} recorded cases with {gc.model}; no device actions."
            )
            run = evaluate_audited(
                audits,
                guard,
                "gemini",
                gc.model,
                digest(provenance),
                {
                    **shared,
                    **gc.model_dump(),
                    "prompt_version": PROMPT_VERSION,
                    "prompt_sha256": digest(PROMPT),
                    "frozen_prompt": PROMPT,
                },
            )
            runs.append(run)
            (destination / "gemini.json").write_text(run.model_dump_json(indent=2))
    finally:
        if guard:
            guard.close()
    (destination / "metrics.json").write_text(
        json.dumps({r.baseline: metrics(r.rows) for r in runs}, indent=2)
    )
    comparison_report(runs, audits, provenance, output)
    typer.echo(f"Report: {output}")
    for run in runs:
        typer.echo(f"{run.baseline}: {run.status}")
    if any(run.status != "completed" for run in runs):
        raise typer.Exit(1)
