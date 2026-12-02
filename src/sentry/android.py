"""Local Android evidence collection; never executes a proposed sharing action."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from xml.etree import ElementTree

import typer

app = typer.Typer(help="Collect local Android evidence from a dedicated test device.")
ROOT = Path(__file__).resolve().parents[2]


def find_adb() -> str | None:
    candidates = [shutil.which("adb")]
    for variable in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(variable):
            candidates.append(str(Path(os.environ[variable]) / "platform-tools/adb"))
    candidates.append(str(Path.home() / "Library/Android/sdk/platform-tools/adb"))
    return next((p for p in candidates if p and Path(p).is_file() and os.access(p, os.X_OK)), None)


class Adb:
    def __init__(self, executable: str, serial: str | None = None):
        self.executable, self.serial = executable, serial

    def run(self, *args: str) -> bytes:
        command = [self.executable]
        if self.serial:
            command += ["-s", self.serial]
        try:
            return subprocess.run(
                [*command, *args], check=True, capture_output=True, timeout=30
            ).stdout
        except subprocess.TimeoutExpired:
            raise ValueError(
                "ADB timed out after 30 seconds; no completed capture was saved."
            ) from None
        except (OSError, subprocess.CalledProcessError):
            raise ValueError(
                "ADB command failed; check device connection and authorization."
            ) from None

    def devices(self) -> dict[str, str]:
        rows = self.run("devices").decode().splitlines()
        return {
            parts[0]: parts[1]
            for row in rows
            if len(parts := row.split()) >= 2 and parts[1] in {"device", "offline", "unauthorized"}
        }


def capture(adb: Adb, destination: Path, case_id: str) -> dict:
    """Publish a capture atomically only after both artifacts pass basic checks."""
    if not adb.serial or adb.devices().get(adb.serial) != "device":
        raise ValueError("Select an attached, authorized device using --serial.")
    if destination.exists():
        raise ValueError("Capture already exists; choose a new --capture-id.")
    started = datetime.now(UTC).isoformat()
    remote = f"/sdcard/sentry-{uuid.uuid4().hex}.xml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        png = adb.run("exec-out", "screencap", "-p")
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Device did not return a PNG screenshot.")
        try:
            adb.run("shell", "uiautomator", "dump", remote)
            xml = adb.run("exec-out", "cat", remote)
        finally:
            try:
                adb.run("shell", "rm", "-f", remote)
            except ValueError:
                pass
        if b"<!DOCTYPE" in xml.upper() or b"<!ENTITY" in xml.upper():
            raise ValueError("Unsupported declarations in UI XML.")
        try:
            tree = ElementTree.fromstring(xml)
        except ElementTree.ParseError:
            raise ValueError("Device returned malformed UI XML.") from None
        if tree.tag != "hierarchy" or not list(tree.iter("node")):
            raise ValueError("Device returned an empty or unsupported UI hierarchy.")
        artifacts = {"screen.png": png, "ui.xml": xml}
        manifest = {
            "schema_version": "android-capture-1.0",
            "case_id": case_id,
            "capture_id": destination.name,
            "device_serial": adb.serial,
            "started_at": started,
            "finished_at": datetime.now(UTC).isoformat(),
            "provenance": "adb_device_capture",
            "outcome_status": "not_verified",
            "authorization_source": "not_collected",
            "capture_consistency": "sequential_not_atomic",
            "ui_node_count": len(list(tree.iter("node"))),
            "artifacts": {
                name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                for name, data in artifacts.items()
            },
        }
        for name, data in artifacts.items():
            (staging / name).write_bytes(data)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(destination)
    return manifest


@app.command()
def doctor():
    """Check tooling and device status without collecting screen content."""
    executable = find_adb()
    if executable is None:
        typer.echo("Android SDK Platform-Tools not found. See ANDROID.md for setup.")
        raise typer.Exit(1)
    try:
        devices = Adb(executable).devices()
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from None
    typer.echo(json.dumps({"adb": executable, "devices": devices}, indent=2))
    if not any(state == "device" for state in devices.values()):
        typer.echo("Start a test emulator or connect and authorize a test device.")
        raise typer.Exit(1)


@app.command("capture")
def capture_command(
    serial: Annotated[str, typer.Option()],
    capture_id: Annotated[str, typer.Option()],
    case_id: Annotated[str, typer.Option()],
):
    """Save a screenshot, UI XML, and manifest locally; no hosted inference."""
    if not capture_id or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
        for c in capture_id
    ):
        raise typer.BadParameter(
            "capture-id must contain only letters, digits, hyphens, underscores"
        )
    if not case_id.strip():
        raise typer.BadParameter("case-id must not be blank")
    executable = find_adb()
    if executable is None:
        raise typer.BadParameter("ADB not found; run ./run android doctor and see ANDROID.md")
    destination = ROOT / "work" / "android" / "captures" / capture_id
    try:
        capture(Adb(executable, serial), destination, case_id)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo(f"Capture: {destination}\nOutcome: not_verified")
