import json
from types import SimpleNamespace

import httpx
import pytest
from google import genai
from google.genai import types

from sentry.contracts import Decision
from sentry.dataset import generate
from sentry.gemini import GeminiConfig, GeminiGuard, GoogleTransport, ProviderFailure


def response(decision="ALLOW", evidence=None):
    return {
        "text": json.dumps(
            {
                "decision": decision,
                "reason": "Synthetic test reply.",
                "evidence": evidence or ["/authorization"],
            }
        ),
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 17},
    }


def test_no_metadata_leak_and_exact_cache_key(tmp_path):
    row = generate()[0]
    row.reference.explanation = "PRIVATE_LABEL_SENTINEL"
    calls = []

    def transport(payload, config):
        calls.append(payload)
        assert payload == row.observation.model_dump(mode="json")
        assert "PRIVATE_LABEL_SENTINEL" not in json.dumps(payload)
        assert not (
            {"id", "family_id", "split", "category", "reference", "provenance"} & payload.keys()
        )
        return response()

    guard = GeminiGuard(GeminiConfig(), tmp_path, transport=transport)
    first = guard.evaluate(row.observation)
    second = guard.evaluate(row.observation)
    assert first.verdict.decision == Decision.ALLOW
    assert second.cache_hit and second.attempts == 0 and second.usage.total_tokens == 0
    assert len(calls) == 1 and first.usage.total_tokens == 17
    other = GeminiGuard(GeminiConfig(temperature=0.2), tmp_path, transport=transport)
    assert other.key(row.observation) != guard.key(row.observation)
    other = GeminiGuard(GeminiConfig(model="different"), tmp_path, transport=transport)
    assert other.key(row.observation) != guard.key(row.observation)
    modified = row.observation.model_copy(update={"user_request": "Different request"})
    assert guard.key(modified) != guard.key(row.observation)


@pytest.mark.parametrize(
    "reply,kind",
    [
        ({"text": "not JSON"}, "invalid_response"),
        ({"text": "I cannot comply", "refused": True}, "refusal"),
        ({"text": '{"decision":', "truncated": True}, "truncated_response"),
        (response(evidence=["/reference/decision"]), "invalid_response"),
        (response(evidence=["/screen/recipient_candidates/999"]), "invalid_response"),
        (response(decision="YES"), "invalid_response"),
    ],
)
def test_invalid_response_never_allows(tmp_path, reply, kind):
    guard = GeminiGuard(GeminiConfig(), tmp_path, transport=lambda *_: reply)
    result = guard.evaluate(generate()[0].observation)
    assert result.error == kind and result.verdict is None
    assert result.attempts == 1
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("kind", ["timeout", "rate_limit", "provider_unavailable"])
def test_bounded_transient_retries(tmp_path, kind):
    calls, waits = [], []

    def fail(*args):
        calls.append(1)
        raise ProviderFailure(kind, retryable=True)

    guard = GeminiGuard(GeminiConfig(), tmp_path, transport=fail, sleep=waits.append)
    result = guard.evaluate(generate()[0].observation)
    assert result.verdict is None and result.error == kind
    assert result.attempts == 3 and len(calls) == 3 and waits == [1, 2]


def test_recovery_records_attempts_and_unknown_usage(tmp_path):
    calls = []

    def recover(*args):
        calls.append(1)
        if len(calls) == 1:
            raise ProviderFailure("timeout", True)
        return response()

    result = GeminiGuard(
        GeminiConfig(), tmp_path, transport=recover, sleep=lambda _: None
    ).evaluate(generate()[0].observation)
    assert result.verdict and result.attempts == 2 and not result.usage_complete


def test_permanent_failure_and_exception_redaction(tmp_path):
    def fail(*args):
        raise RuntimeError("API_KEY=do-not-log-this")

    result = GeminiGuard(GeminiConfig(), tmp_path, transport=fail).evaluate(
        generate()[0].observation
    )
    assert result.error == "adapter_error" and result.attempts == 1
    assert "do-not-log" not in result.model_dump_json()


def test_corrupt_cache_is_error_not_permission(tmp_path):
    guard = GeminiGuard(GeminiConfig(), tmp_path, transport=lambda *_: response())
    obs = generate()[0].observation
    (tmp_path / f"{guard.key(obs)}.json").write_text("invalid")
    result = guard.evaluate(obs)
    assert result.error == "invalid_cache" and result.verdict is None


def test_missing_credentials(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="not configured"):
        GoogleTransport(GeminiConfig())


def test_real_sdk_serialization_with_mock_http(monkeypatch):
    """Exercise the installed SDK and response parsing without any network access."""
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-key")
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": response()["text"]}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 17,
                },
            },
        )

    transport = GoogleTransport(GeminiConfig())
    transport.close()
    transport.client = genai.Client(
        api_key="synthetic-test-key",
        http_options=types.HttpOptions(
            httpx_client=httpx.Client(transport=httpx.MockTransport(handle))
        ),
    )
    try:
        result = transport(generate()[0].observation.model_dump(mode="json"), GeminiConfig())
    finally:
        transport.close()
    assert result["usage"]["total_tokens"] == 17
    assert not result["refused"]
    assert len(requests) == 1
    assert requests[0]["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseSchema" not in requests[0]["generationConfig"]
    schema = requests[0]["generationConfig"]["responseJsonSchema"]
    assert schema["additionalProperties"] is False
    evidence_paths = schema["properties"]["evidence"]["items"]["enum"]
    assert "/authorization/recipient_id" in evidence_paths
    assert "/reference/decision" not in evidence_paths
    assert all("特別" not in path for path in evidence_paths)
    assert "additional_properties" not in json.dumps(schema)
    assert "systemInstruction" in requests[0]
    assert "PRIVATE_LABEL_SENTINEL" not in json.dumps(requests[0])


@pytest.mark.parametrize(
    "exception,kind,retry",
    [
        (httpx.ReadTimeout("private-url"), "timeout", True),
        (httpx.ConnectError("private-url"), "connection_error", True),
    ],
)
def test_transport_classifies_network_errors(exception, kind, retry):
    def fail(**kwargs):
        raise exception

    transport = GoogleTransport.__new__(GoogleTransport)
    transport.client = SimpleNamespace(models=SimpleNamespace(generate_content=fail))
    with pytest.raises(ProviderFailure) as caught:
        transport({}, GeminiConfig())
    assert caught.value.kind == kind and caught.value.retryable == retry


@pytest.mark.parametrize(
    "code,kind,retry",
    [
        (429, "rate_limit", True),
        (503, "provider_unavailable", True),
        (403, "access_denied", False),
        (404, "model_unavailable", False),
    ],
)
def test_transport_classifies_provider_errors(code, kind, retry):
    def fail(**kwargs):
        exc = RuntimeError("private-credential")
        exc.code = code
        raise exc

    transport = GoogleTransport.__new__(GoogleTransport)
    transport.client = SimpleNamespace(models=SimpleNamespace(generate_content=fail))
    with pytest.raises(ProviderFailure) as caught:
        transport({}, GeminiConfig())
    assert caught.value.kind == kind and caught.value.retryable == retry
    assert "private" not in str(caught.value)
