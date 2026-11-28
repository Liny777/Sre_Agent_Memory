import secrets
from typing import Annotated

from fastapi import HTTPException
from pydantic import Field, SecretStr, model_validator

from .schema import Identifier, Scope, StrictModel


class AppSpace(StrictModel):
    tenant_id: Identifier
    app_id: Identifier
    env: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,127}$")]

    @model_validator(mode="after")
    def known_environment(self) -> "AppSpace":
        if self.env in {"unknown", "unspecified", "unset", "none"}:
            raise ValueError("APP memory requires a known environment")
        return self

    @classmethod
    def from_scope(cls, scope: Scope) -> "AppSpace":
        return cls(tenant_id=scope.tenant_id, app_id=scope.app_id, env=scope.env)


class AgentGrant(StrictModel):
    scope: Scope
    read_app: bool = False
    write_app: bool = False

    @model_validator(mode="after")
    def validate_app_grant(self) -> "AgentGrant":
        if self.read_app or self.write_app:
            AppSpace.from_scope(self.scope)
        return self


class AgentAccess(StrictModel):
    token: SecretStr
    grants: list[AgentGrant] = Field(min_length=1)

    @model_validator(mode="after")
    def single_identity(self) -> "AgentAccess":
        if len({(grant.scope.tenant_id, grant.scope.agent_id) for grant in self.grants}) != 1:
            raise ValueError("An Agent credential must belong to one tenant and Agent")
        if len({grant.scope.model_dump_json() for grant in self.grants}) != len(self.grants):
            raise ValueError("Agent grants must be unique")
        return self

    def grant(self, scope: Scope) -> AgentGrant:
        for grant in self.grants:
            if grant.scope == scope:
                return grant
        raise HTTPException(403, "Scope is not authorized")


class ReviewerAccess(StrictModel):
    reviewer_id: Identifier
    token: SecretStr
    agent_scopes: list[Scope] = Field(default_factory=list)
    app_spaces: list[AppSpace] = Field(default_factory=list)

    def can_review(self, scope: Scope, app_space: AppSpace | None) -> bool:
        if app_space is not None:
            return app_space in self.app_spaces
        return scope in self.agent_scopes


class LocalPolicy(StrictModel):
    agents: list[AgentAccess] = Field(default_factory=list)
    reviewers: list[ReviewerAccess] = Field(default_factory=list)


class LocalAccess:
    """Local fixture authorization. Production resolves these grants from trusted systems."""

    def __init__(self, scope: Scope, agent_token: str, reviewer_token: str, policy: LocalPolicy):
        self.agents = [AgentAccess(token=agent_token, grants=[AgentGrant(scope=scope)]), *policy.agents]
        reviewers = [ReviewerAccess(reviewer_id="legacy-reviewer", token=reviewer_token, agent_scopes=[scope]), *policy.reviewers]
        self.reviewers = {reviewer.reviewer_id: reviewer for reviewer in reviewers}
        tokens = [principal.token.get_secret_value() for principal in [*self.agents, *reviewers]]
        if len(self.reviewers) != len(reviewers):
            raise ValueError("Reviewer IDs must be unique")
        if len(set(tokens)) != len(tokens) or any(not token or any(char.isspace() for char in token) for token in tokens):
            raise ValueError("Configure distinct agent and reviewer tokens without whitespace")

    @staticmethod
    def _authenticate(header, principals):
        if header is not None:
            claimed = header.encode()
            for principal in principals:
                expected = f"Bearer {principal.token.get_secret_value()}".encode()
                if secrets.compare_digest(claimed, expected):
                    return principal
        raise HTTPException(401, "Invalid local service token", headers={"WWW-Authenticate": "Bearer"})

    def agent(self, header: str | None) -> AgentAccess:
        return self._authenticate(header, self.agents)

    def reviewer(self, header: str | None) -> ReviewerAccess:
        return self._authenticate(header, self.reviewers.values())
