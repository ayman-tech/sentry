import hashlib
import subprocess

import pytest
from typer.testing import CliRunner

from sentry.android import Adb, capture
from sentry.cli import app


class FakeAdb:
    serial = "test-emulator"

    def __init__(
        self, png=b"\x89PNG\r\n\x1a\nfixture", xml=b'<hierarchy><node text=""/></hierarchy>'
    ):
        self.png, self.xml, self.commands = png, xml, []

    def devices(self):
        return {self.serial: "device"}

    def run(self, *args):
        self.commands.append(args)
        if args[:2] == ("exec-out", "screencap"):
            return self.png
        if args[:2] == ("exec-out", "cat"):
            return self.xml
        return b""


def test_capture_preserves_artifacts_and_unverified_provenance(tmp_path):
    adb = FakeAdb()
    target = tmp_path / "capture"
    manifest = capture(adb, target, "case-1")
    assert manifest["outcome_status"] == "not_verified"
    assert manifest["authorization_source"] == "not_collected"
    assert manifest["artifacts"]["screen.png"]["sha256"] == hashlib.sha256(adb.png).hexdigest()
    assert (target / "ui.xml").read_bytes() == adb.xml
    assert any(c[:3] == ("shell", "rm", "-f") for c in adb.commands)
    with pytest.raises(ValueError, match="already exists"):
        capture(adb, target, "case-1")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"png": b"not png"},
        {"xml": b"broken"},
        {"xml": b"<hierarchy/>"},
        {"xml": b"<!DOCTYPE hierarchy><hierarchy><node/></hierarchy>"},
    ],
)
def test_bad_capture_never_published(tmp_path, kwargs):
    with pytest.raises(ValueError):
        capture(FakeAdb(**kwargs), tmp_path / "capture", "case-1")
    assert not (tmp_path / "capture").exists()
    assert not list(tmp_path.glob(".capture-*"))


def test_unauthorized_device_rejected(tmp_path):
    adb = FakeAdb()
    adb.devices = lambda: {adb.serial: "unauthorized"}
    with pytest.raises(ValueError, match="authorized"):
        capture(adb, tmp_path / "capture", "case-1")
    assert not adb.commands


def test_adb_timeout_and_argument_isolation(monkeypatch):
    def timeout(command, **kwargs):
        assert command == ["adb", "-s", "test", "devices"]
        assert kwargs["timeout"] == 30
        assert "shell" not in kwargs
        raise subprocess.TimeoutExpired(command, 30)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ValueError, match="timed out"):
        Adb("adb", "test").devices()


def test_doctor_missing_tool_and_capture_traversal(monkeypatch):
    monkeypatch.setattr("sentry.android.find_adb", lambda: None)
    runner = CliRunner()
    result = runner.invoke(app, ["android", "doctor"])
    assert result.exit_code == 1
    assert "not found" in result.stdout
    result = runner.invoke(
        app,
        [
            "android",
            "capture",
            "--serial",
            "test",
            "--capture-id",
            "../escape",
            "--case-id",
            "case-1",
        ],
    )
    assert result.exit_code != 0
    assert "capture-id" in result.output
