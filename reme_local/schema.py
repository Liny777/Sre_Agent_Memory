import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, model_validator


Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
OwnerType = Literal["agent", "app"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Scope(StrictModel):
    tenant_id: Identifier
    agent_id: Identifier
    app_id: Identifier
    env: Identifier


class RecallRequest(StrictModel):
    run_id: Identifier
    query: Note
    scope: Scope


class Evidence(StrictModel):
    source_id: Identifier
    summary: Note


class SourceRef(StrictModel):
    source_type: Literal["session", "tool"]
    source_id: Identifier


class CaptureRequest(StrictModel):
    run_id: Identifier
    session_id: Identifier
    scope: Scope
    question: Note
    evidence: list[Evidence] = Field(min_length=1, max_length=8)
    verified_root_cause: Note | None = None
    target: OwnerType = "agent"
    fact_key: Identifier | None = None
    base_version: PositiveInt | None = None

    @model_validator(mode="after")
    def validate_target(self) -> Self:
        if self.target == "app" and self.fact_key is None:
            raise ValueError("App capture requires fact_key")
        if self.target == "agent" and (self.fact_key is not None or self.base_version is not None):
            raise ValueError("fact_key and base_version are only accepted for app capture")
        return self


class ReviewRequest(StrictModel):
    decision: Literal["approve", "reject"]
    version: Literal[1]


class RecallItem(StrictModel):
    memory_id: str
    version: PositiveInt = 1
    text: str
    source_refs: list[SourceRef]
    owner_type: OwnerType = Field(default="agent", exclude_if=lambda owner: owner == "agent")


class RecallResponse(StrictModel):
    items: list[RecallItem] = Field(default_factory=list)


_SECRET = re.compile(
    r"(?i)\b(?:bearer\s+[\w.+=/-]+|(?:api[_-]?key|access[_-]?token|password|secret)"
    r"\s*[:=]\s*(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s,;]+))"
)


def clean_summary(text: str) -> str:
    return _SECRET.sub("[REDACTED]", text.strip())


def clean_capture(request: CaptureRequest) -> CaptureRequest:
    return request.model_copy(update={
        "question": clean_summary(request.question),
        "evidence": [
            item.model_copy(update={"summary": clean_summary(item.summary)})
            for item in request.evidence
        ],
        "verified_root_cause": clean_summary(request.verified_root_cause or "") or None,
    })


def render_capture(request: CaptureRequest) -> str:
    evidence = "\n".join(f"- {item.summary}" for item in request.evidence)
    root_cause = request.verified_root_cause or "无已确认根因。"
    return (
        f"## 问题\n{request.question}\n\n"
        f"## 本次工具证据\n{evidence}\n\n"
        f"## 已确认根因\n{root_cause}"
    )


def source_refs(request: CaptureRequest) -> list[SourceRef]:
    refs = [SourceRef(source_type="session", source_id=request.session_id)]
    refs.extend(
        SourceRef(source_type="tool", source_id=source_id)
        for source_id in dict.fromkeys(item.source_id for item in request.evidence)
    )
    return refs
