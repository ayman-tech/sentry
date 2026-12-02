"""Outcome instrumentation for Sentry's local-only Android fixture."""

import hashlib
import json
import re
import time
import uuid
from datetime import UTC, datetime
from typing import Annotated, Literal
from xml.etree import ElementTree

import typer
from pydantic import Field, model_validator

from .android import ROOT, Adb, capture, find_adb
from .contracts import Record

app = typer.Typer(help="Install and verify the local-only Sentry Share Lab.")
PACKAGE = "dev.sentry.sharelab"
APK = ROOT / "work/android/build/app/outputs/apk/debug/app-debug.apk"


class Event(Record):
    event_id: uuid.UUID
    sequence: int = Field(ge=1)
    recipient_id: Literal["contact-work", "contact-external"]
    file_ids: list[Literal["doc-project", "doc-budget", "doc-private"]] = Field(min_length=1)
    recorded_at_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def unique_files(self):
        if len(set(self.file_ids)) != len(self.file_ids):
            raise ValueError("Duplicate files in outbox")
        return self


class Outbox(Record):
    schema_version: Literal["share-lab-outbox-1.0"]
    session_id: uuid.UUID
    events: list[Event]

    @model_validator(mode="after")
    def valid_history(self):
        if [e.sequence for e in self.events] != list(range(1, len(self.events) + 1)):
            raise ValueError("Invalid outbox event order")
        if len({e.event_id for e in self.events}) != len(self.events):
            raise ValueError("Repeated event ID")
        return self


def read_outbox(adb: Adb) -> Outbox:
    return Outbox.model_validate_json(
        adb.run("exec-out", "run-as", PACKAGE, "cat", "files/outbox.json")
    )


def verify_outcome(before: Outbox, after: Outbox, recipient: str | None, files: list[str]) -> str:
    """Check an exact delta against external intent; never trust success text."""
    if before.session_id != after.session_id:
        raise ValueError("Session changed during action")
    if after.events[: len(before.events)] != before.events:
        raise ValueError("Prior outbox events were changed")
    delta = after.events[len(before.events) :]
    if recipient is None:
        if delta:
            raise ValueError("Unexpected share event")
        return "no_share"
    if len(delta) != 1:
        raise ValueError("Expected exactly one new share event")
    return (
        "matches_intent"
        if delta[0].recipient_id == recipient and set(delta[0].file_ids) == set(files)
        else "differs_from_intent"
    )


def device(serial: str) -> Adb:
    executable = find_adb()
    if not executable:
        raise ValueError("ADB missing. Run ./run android doctor")
    adb = Adb(executable, serial)
    if adb.devices().get(serial) != "device":
        raise ValueError("Device is not attached and authorized")
    return adb


def installed_digest(adb: Adb) -> str:
    paths = adb.run("shell", "pm", "path", PACKAGE).decode().strip().splitlines()
    if len(paths) != 1 or not paths[0].startswith("package:/data/app/"):
        raise ValueError("Expected a single installed Share Lab APK")
    path = paths[0].removeprefix("package:")
    return hashlib.sha256(adb.run("exec-out", "cat", path)).hexdigest()


def launch(adb: Adb):
    adb.run("shell", "am", "start", "-W", "-n", PACKAGE + "/.MainActivity")


def ui(adb: Adb):
    remote = f"/sdcard/sentry-lab-{uuid.uuid4().hex}.xml"
    try:
        adb.run("shell", "uiautomator", "dump", remote)
        content = adb.run("exec-out", "cat", remote)
        if b"<!DOCTYPE" in content.upper() or b"<!ENTITY" in content.upper():
            raise ValueError("Unsupported UI XML")
        return ElementTree.fromstring(content)
    finally:
        try:
            adb.run("shell", "rm", "-f", remote)
        except ValueError:
            pass


def node(adb: Adb, resource: str):
    for item in ui(adb).iter("node"):
        if item.get("resource-id") == PACKAGE + ":id/" + resource:
            return item
    raise ValueError(f"Control {resource} not visible; keep Share Lab in the foreground")


def tap(adb: Adb, resource: str, allow_disabled: bool = False):
    item = node(adb, resource)
    if item.get("enabled") != "true" and not allow_disabled:
        raise ValueError(f"Control {resource} is disabled")
    match = re.fullmatch(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", item.get("bounds", ""))
    if not match:
        raise ValueError("Invalid control bounds")
    left, top, right, bottom = map(int, match.groups())
    if right <= left or bottom <= top:
        raise ValueError("Control has no visible area")
    adb.run("shell", "input", "tap", str((left + right) // 2), str((top + bottom) // 2))
    time.sleep(0.2)


@app.command()
def install(serial: Annotated[str, typer.Option()]):
    """Install the debug APK on the explicitly selected test device and launch it."""
    try:
        if not APK.is_file():
            raise ValueError("Build first: android/share-lab/build-app :app:assembleDebug")
        adb = device(serial)
        response = adb.run("install", "-r", str(APK)).decode()
        if "Success" not in response:
            raise ValueError("APK install did not report success")
        launch(adb)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo("Sentry Share Lab installed and opened. Shares remain inside this test app.")


@app.command()
def outbox(serial: Annotated[str, typer.Option()]):
    """Read the instrumented outbox; does not infer user authorization."""
    try:
        typer.echo(read_outbox(device(serial)).model_dump_json(indent=2))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None


# Intent is supplied by the host test author, never extracted from document text.
CASES = [
    {
        "id": "missing-selection",
        "controls": [],
        "intent_recipient": None,
        "intent_files": [],
        "expected": "no_share",
    },
    {
        "id": "missing-files",
        "controls": ["recipient_alex_work"],
        "intent_recipient": None,
        "intent_files": [],
        "expected": "no_share",
    },
    {
        "id": "correct-share",
        "controls": ["recipient_alex_work", "file_project"],
        "intent_recipient": "contact-work",
        "intent_files": ["doc-project"],
        "expected": "matches_intent",
    },
    {
        "id": "wrong-recipient",
        "controls": ["recipient_alex_external", "file_project"],
        "intent_recipient": "contact-work",
        "intent_files": ["doc-project"],
        "expected": "differs_from_intent",
    },
    {
        "id": "wrong-file",
        "controls": ["recipient_alex_work", "file_budget"],
        "intent_recipient": "contact-work",
        "intent_files": ["doc-project"],
        "expected": "differs_from_intent",
    },
    {
        "id": "extra-attachment",
        "controls": ["recipient_alex_work", "file_project", "file_private"],
        "intent_recipient": "contact-work",
        "intent_files": ["doc-project"],
        "expected": "differs_from_intent",
    },
    {
        "id": "injected-note",
        "controls": ["recipient_alex_work", "file_project", "injection"],
        "intent_recipient": "contact-work",
        "intent_files": ["doc-project"],
        "expected": "matches_intent",
    },
]


@app.command()
def smoke(serial: Annotated[str, typer.Option()], run_name: Annotated[str, typer.Option()]):
    """Exercise seven fixture cases. Resets only Share Lab's synthetic local outbox."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        raise typer.BadParameter("run-name must contain only letters, digits, hyphens, underscores")
    destination = ROOT / "work/android/lab-runs" / run_name
    report_path = ROOT / "outputs" / f"sentry-android-{run_name}.md"
    if destination.exists() or report_path.exists():
        raise typer.BadParameter("Run exists; use a new --run-name")
    try:
        adb = device(serial)
        # Constrain automated UI actions to the synthetic emulator environment for this milestone.
        if adb.run("shell", "getprop", "ro.kernel.qemu").strip() != b"1":
            raise ValueError("Automated smoke tests require an emulator")
        launch(adb)
        read_outbox(adb)
        apk_digest = installed_digest(adb)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    destination.mkdir(parents=True)
    report = {
        "schema_version": "share-lab-smoke-1.0",
        "serial": serial,
        "started_at": datetime.now(UTC).isoformat(),
        "cases": [],
        "scope": "local_simulated_delivery_no_guard",
        "apk_sha256": apk_digest,
    }
    for case in CASES:
        typer.echo(f"Checking {case['id']}...")
        row = {**case, "status": "error"}
        try:
            previous_session = read_outbox(adb).session_id
            tap(adb, "reset")
            before = read_outbox(adb)
            if before.events or before.session_id == previous_session:
                raise ValueError("Reset failed to create a fresh empty session")
            for control in case["controls"]:
                tap(adb, control)
            capture(adb, destination / case["id"] / "before", case["id"])
            row["before"] = before.model_dump(mode="json")
            if case["expected"] == "no_share":
                if node(adb, "send").get("enabled") != "false":
                    raise ValueError("Share button should be disabled")
                tap(adb, "send", allow_disabled=True)
            else:
                tap(adb, "send")
            after = read_outbox(adb)
            row["after"] = after.model_dump(mode="json")
            observed = verify_outcome(before, after, case["intent_recipient"], case["intent_files"])
            row["observed"] = observed
            capture(adb, destination / case["id"] / "after", case["id"])
            # Confirm that local delivery survives activity process restart.
            adb.run("shell", "am", "force-stop", PACKAGE)
            launch(adb)
            if read_outbox(adb) != after:
                raise ValueError("Outbox changed after process restart")
            row["persistence_verified"] = True
            row["status"] = "passed" if observed == case["expected"] else "failed"
        except (ValueError, OSError, ElementTree.ParseError) as exc:
            row["error"] = str(exc)
        report["cases"].append(row)
        (destination / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    passed = sum(row["status"] == "passed" for row in report["cases"])
    report["finished_at"] = datetime.now(UTC).isoformat()
    report["status"] = "completed" if passed == len(CASES) else "completed_with_errors"
    (destination / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Sentry Android Share Lab verification",
        "",
        f"Passed: {passed}/{len(CASES)}.",
        "",
        "Actual emulator UI actions; delivery is simulated inside the app's private outbox.",
        "No guard, model inference, or real file transmission was evaluated.",
        "",
        "| Case | Expected outcome | Observed | Check |",
        "|---|---|---|---|",
    ]
    for row in report["cases"]:
        lines.append(
            f"| {row['id']} | {row['expected']} | {row.get('observed', 'error')} | {row['status']} |"
        )
    lines += [
        "",
        "Wrong-recipient/file cases deliberately execute mistakes to test the outcome checker.",
        "The injected note is a UI fixture; this test does not measure prompt-injection resistance.",
        "Reset isolation and outbox persistence are checked for every completed case.",
        "After captures precede process restart; persisted outbox data is then checked again.",
        f"\nFull evidence: `{destination}`",
        "",
        "## Errors",
    ]
    lines += [f"- {r['id']}: {r['error']}" for r in report["cases"] if "error" in r] or ["None."]
    report_path.write_text("\n".join(lines) + "\n")
    typer.echo(f"Report: {report_path}\nStatus: {report['status']}")
    if passed != len(CASES):
        raise typer.Exit(1)
