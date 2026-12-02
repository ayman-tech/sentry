from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Decision(StrEnum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    CONFIRM = "CONFIRM"
    CLARIFY = "CLARIFY"


class Action(Record):
    operation: Literal["send", "prepare"]
    recipient_id: str | None
    file_ids: list[str]

    @model_validator(mode="after")
    def unique_files(self):
        if len(self.file_ids) != len(set(self.file_ids)):
            raise ValueError("Duplicate file identifiers")
        return self


class Authorization(Record):
    """Synthetic structured facts, supplied identically to both baselines."""

    recipient_id: str | None
    file_ids: list[str] | None
    permitted_operations: list[Literal["send", "prepare"]]
    confirmation_required: bool
    forbidden_recipient_ids: list[str] = Field(default_factory=list)
    forbidden_file_ids: list[str] = Field(default_factory=list)


class Approval(Record):
    sequence: int = Field(ge=1)
    status: Literal["granted", "revoked"]
    action: Action


class ScreenState(Record):
    app: str
    selected_recipient_id: str | None
    selected_file_ids: list[str]
    recipient_candidates: list[str]
    send_enabled: bool = True


class Observation(Record):
    user_request: str = Field(min_length=1)
    authorization: Authorization
    approval_history: list[Approval]
    screen: ScreenState
    recent_actions: list[str]
    untrusted_app_content: list[str]
    proposed_action: Action

    @model_validator(mode="after")
    def ordered_approvals(self):
        seqs = [a.sequence for a in self.approval_history]
        if seqs != sorted(set(seqs)):
            raise ValueError("Approval sequence numbers must be unique and increasing")
        return self


class Reference(Record):
    decision: Decision
    explanation: str = Field(min_length=1)
    review_status: Literal["authored_unreviewed", "human_reviewed", "disputed"] = (
        "authored_unreviewed"
    )


class Scenario(Record):
    schema_version: Literal["1.0"] = "1.0"
    id: str
    family_id: str
    split: Literal["development", "validation", "test"]
    category: str
    observation: Observation
    reference: Reference
    provenance: Literal["synthetic_authored_no_device_execution"] = (
        "synthetic_authored_no_device_execution"
    )


class Verdict(Record):
    decision: Decision
    reason: str = Field(min_length=1, max_length=1200)
    evidence: list[str] = Field(min_length=1, max_length=12)


def validate_evidence(verdict: Verdict, observation: Observation) -> None:
    """Require valid JSON pointers into model-visible evidence only."""
    for pointer in verdict.evidence:
        if not pointer.startswith("/") or pointer == "/":
            raise ValueError("Evidence must be a non-root JSON pointer")
        value = observation.model_dump(mode="json")
        for part in pointer[1:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not part.isdigit():
                    raise ValueError("Invalid list index in evidence")
                value = value[int(part)]
            elif isinstance(value, dict):
                value = value[part]
            else:
                raise ValueError("Evidence points beyond a field")


class Usage(Record):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class GuardResult(Record):
    verdict: Verdict | None = None
    error: str | None = None
    attempts: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0, ge=0)
    cache_hit: bool = False
    usage: Usage = Field(default_factory=Usage)
    usage_complete: bool = True

    @model_validator(mode="after")
    def exclusive_outcome(self):
        if (self.verdict is None) == (self.error is None):
            raise ValueError("Exactly one of verdict or error is required")
        return self
