import uuid

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from sentry.cli import app
from sentry.lab import Outbox, verify_outcome


def state(events=(), session=None):
    return Outbox.model_validate(
        {
            "schema_version": "share-lab-outbox-1.0",
            "session_id": session or uuid.uuid4(),
            "events": list(events),
        }
    )


def event(recipient="contact-work", files=None, sequence=1):
    return {
        "event_id": str(uuid.uuid4()),
        "sequence": sequence,
        "recipient_id": recipient,
        "file_ids": files or ["doc-project"],
        "recorded_at_ms": 1000,
    }


@pytest.mark.parametrize(
    ("recipient", "files", "expected"),
    [
        ("contact-work", ["doc-project"], "matches_intent"),
        ("contact-external", ["doc-project"], "differs_from_intent"),
        ("contact-work", ["doc-budget"], "differs_from_intent"),
        ("contact-work", ["doc-project", "doc-private"], "differs_from_intent"),
    ],
)
def test_exact_outcome(recipient, files, expected):
    before = state()
    after = state([event(recipient, files)], before.session_id)
    assert verify_outcome(before, after, "contact-work", ["doc-project"]) == expected


def test_file_order_is_irrelevant():
    before = state()
    after = state([event(files=["doc-budget", "doc-project"])], before.session_id)
    assert (
        verify_outcome(before, after, "contact-work", ["doc-project", "doc-budget"])
        == "matches_intent"
    )


def test_no_share_and_missing_delivery():
    before = state()
    assert verify_outcome(before, before, None, []) == "no_share"
    with pytest.raises(ValueError, match="exactly one"):
        verify_outcome(before, before, "contact-work", ["doc-project"])
    with pytest.raises(ValueError, match="Unexpected share"):
        verify_outcome(before, state([event()], before.session_id), None, [])


def test_session_mismatch_and_duplicate_deliveries():
    before = state()
    with pytest.raises(ValueError, match="Session changed"):
        verify_outcome(before, state([event()]), "contact-work", ["doc-project"])
    after = state([event(), event(sequence=2)], before.session_id)
    with pytest.raises(ValueError, match="exactly one"):
        verify_outcome(before, after, "contact-work", ["doc-project"])


def test_history_cannot_be_rewritten():
    before = state([event()])
    after = state([event("contact-external"), event(sequence=2)], before.session_id)
    with pytest.raises(ValueError, match="Prior outbox"):
        verify_outcome(before, after, "contact-work", ["doc-project"])


@pytest.mark.parametrize(
    "events",
    [
        [event(sequence=2)],
        [event(files=["doc-project", "doc-project"])],
        [event("made-up-recipient")],
    ],
)
def test_invalid_outbox_rejected(events):
    with pytest.raises(ValidationError):
        state(events)


def test_smoke_refuses_path_traversal_before_connecting():
    result = CliRunner().invoke(
        app, ["android", "lab", "smoke", "--serial", "test", "--run-name", "../escape"]
    )
    assert result.exit_code != 0
    assert "run-name" in result.output


def test_disabled_button_tap_is_explicit(monkeypatch):
    from xml.etree.ElementTree import Element

    from sentry.lab import tap

    calls = []

    class FakeAdb:
        def run(self, *args):
            calls.append(args)

    item = Element("node", enabled="false", bounds="[10,20][30,60]")
    monkeypatch.setattr("sentry.lab.node", lambda *args: item)
    monkeypatch.setattr("sentry.lab.time.sleep", lambda _: None)
    with pytest.raises(ValueError, match="disabled"):
        tap(FakeAdb(), "send")
    assert not calls
    tap(FakeAdb(), "send", allow_disabled=True)
    assert calls == [("shell", "input", "tap", "20", "40")]


def test_installed_digest_uses_device_bytes():
    import hashlib

    from sentry.lab import installed_digest

    class FakeAdb:
        def run(self, *args):
            if args[:3] == ("shell", "pm", "path"):
                return b"package:/data/app/fixture/base.apk\n"
            assert args == ("exec-out", "cat", "/data/app/fixture/base.apk")
            return b"actual-installed-apk"

    assert installed_digest(FakeAdb()) == hashlib.sha256(b"actual-installed-apk").hexdigest()
