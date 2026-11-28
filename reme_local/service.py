import asyncio
import fcntl
import hashlib
import json
import logging
import os
import sqlite3
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .access import AgentAccess, AppSpace, LocalAccess, LocalPolicy, ReviewerAccess
from .app_workspaces import AppWorkspaces
from .config import secret_from_env
from .provider import ReMeProvider
from .schema import (
    CaptureRequest, Identifier, RecallItem, RecallRequest, RecallResponse,
    ReviewRequest, Scope, clean_capture, clean_summary, render_capture, source_refs,
)


log = logging.getLogger(__name__)
DEMO_SCOPE = Scope(tenant_id="demo", agent_id="ops", app_id="checkout", env="test")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    agent_token: str = field(repr=False)
    reviewer_token: str = field(repr=False)
    scope: Scope = field(default_factory=DEMO_SCOPE.model_copy)
    extract_with_llm: bool = False
    docs_enabled: bool = True
    policy: LocalPolicy = field(default_factory=LocalPolicy, repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        policy_path = os.environ.get("MEMORY_APP_POLICY_FILE")
        try:
            policy = LocalPolicy.model_validate_json(Path(policy_path).read_bytes()) if policy_path else LocalPolicy()
        except (OSError, ValueError):
            raise ValueError("Invalid MEMORY_APP_POLICY_FILE") from None
        return cls(
            data_dir=Path(os.environ.get("MEMORY_DATA_DIR", ".local-data")),
            agent_token=secret_from_env("MEMORY_AGENT_TOKEN"),
            reviewer_token=secret_from_env("MEMORY_REVIEWER_TOKEN"),
            scope=Scope(**{
                key: os.environ.get(f"MEMORY_{key.upper()}", value)
                for key, value in DEMO_SCOPE.model_dump().items()
            }),
            extract_with_llm=os.environ.get("MEMORY_EXTRACT_WITH_LLM") == "1",
            docs_enabled=os.environ.get("MEMORY_DOCS_ENABLED") != "0",
            policy=policy,
        )


_RECORDS_TABLE = """
CREATE TABLE IF NOT EXISTS records (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    run_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    payload TEXT,
    source_refs TEXT NOT NULL,
    status TEXT NOT NULL,
    draft_hash TEXT,
    error TEXT,
    target TEXT NOT NULL CHECK(target IN ('agent', 'app')),
    space_key TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    base_version INTEGER,
    memory_id TEXT NOT NULL,
    revision INTEGER,
    reviewer_id TEXT,
    UNIQUE (scope, run_id, target, fact_key)
);
"""
_INDEXES = """
CREATE INDEX IF NOT EXISTS records_scope_status ON records (scope, status);
CREATE INDEX IF NOT EXISTS records_space_status ON records (space_key, status);
CREATE UNIQUE INDEX IF NOT EXISTS records_app_active ON records(memory_id)
    WHERE target='app' AND status='ACTIVE';
CREATE UNIQUE INDEX IF NOT EXISTS records_app_publishing ON records(memory_id)
    WHERE target='app' AND status='PUBLISHING';
CREATE UNIQUE INDEX IF NOT EXISTS records_app_revision ON records(memory_id, revision)
    WHERE target='app' AND revision IS NOT NULL;
"""


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def migrate_records(db: sqlite3.Connection) -> None:
    columns = {row[1] for row in db.execute("PRAGMA table_info(records)")}
    if columns and "target" not in columns:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("ALTER TABLE records RENAME TO legacy_records")
            db.execute(_RECORDS_TABLE)
            db.execute("""
                INSERT INTO records (
                    id, scope, run_id, request_hash, payload, source_refs, status, draft_hash, error,
                    target, space_key, fact_key, memory_id, revision
                )
                SELECT id, scope, run_id, request_hash, payload, source_refs, status, draft_hash, error,
                    'agent', '', '', id, 1 FROM legacy_records
            """)
            db.execute("DROP TABLE legacy_records")
    else:
        db.execute(_RECORDS_TABLE)
    db.executescript(_INDEXES)


def memory_path(row: sqlite3.Row) -> str:
    return f"daily/sre/{row['memory_id']}/v{row['revision']}.md"


def app_space(row: sqlite3.Row) -> AppSpace | None:
    return AppSpace.model_validate_json(row["space_key"]) if row["target"] == "app" else None


def index_probe(record_id: str) -> str:
    return f"remeprobe{record_id}"


class MemoryService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.access = LocalAccess(settings.scope, settings.agent_token, settings.reviewer_token, settings.policy)
        self.app_enabled = bool(settings.policy.agents or settings.policy.reviewers)
        self.root = settings.data_dir.resolve()
        self.staging = self.root / "staging"
        self.provider = ReMeProvider(
            self.root / "published", staging_root=self.staging,
            extraction_enabled=settings.extract_with_llm,
        )
        self.apps = AppWorkspaces(self.root / "tenants")
        self.db: sqlite3.Connection

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.root / "service.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("This data directory already has a memory worker") from exc
            self.db = sqlite3.connect(self.root / "memory.sqlite3")
            try:
                self.db.row_factory = sqlite3.Row
                self.db.execute("PRAGMA journal_mode=WAL")
                migrate_records(self.db)
                with self.db:
                    self.db.execute("UPDATE records SET status='QUEUED' WHERE status='EXTRACTING'")
                await self.provider.start()
                worker = asyncio.create_task(self.work())
                try:
                    yield
                finally:
                    worker.cancel()
                    with suppress(asyncio.CancelledError):
                        await worker
                    try:
                        await self.apps.close()
                    finally:
                        await self.provider.close()
            finally:
                self.db.close()

    def get(self, record_id: str) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM records WHERE id=?", (record_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Record not found")
        return row

    def get_job(self, record_id: str, agent: AgentAccess) -> sqlite3.Row:
        row = self.get(record_id)
        allowed = any(
            grant.scope.model_dump_json() == row["scope"] and (row["target"] == "agent" or grant.write_app)
            for grant in agent.grants
        )
        if not allowed:
            raise HTTPException(404, "Record not found")
        return row

    def get_for_review(self, record_id: str, reviewer: ReviewerAccess) -> sqlite3.Row:
        row = self.get(record_id)
        if not reviewer.can_review(Scope.model_validate_json(row["scope"]), app_space(row)):
            raise HTTPException(404, "Record not found")
        return row

    def enqueue(self, request: CaptureRequest, agent: AgentAccess) -> sqlite3.Row:
        grant = agent.grant(request.scope)
        is_app = request.target == "app"
        if is_app and not grant.write_app:
            raise HTTPException(403, "APP write is not authorized")
        space_key = AppSpace.from_scope(grant.scope).model_dump_json() if is_app else ""
        scope_key = grant.scope.model_dump_json()
        fact_key = request.fact_key or ""
        cleaned = clean_capture(request)
        payload = cleaned.model_dump_json(exclude=None if is_app else {"target", "fact_key", "base_version"})
        request_hash = digest(payload)
        refs = json.dumps([ref.model_dump() for ref in source_refs(cleaned)])
        record_id = uuid.uuid4().hex
        memory_id = digest(json.dumps(["app", space_key, fact_key])) if is_app else record_id
        with self.db:
            self.db.execute(
                """INSERT INTO records (
                       id, scope, run_id, request_hash, payload, source_refs, status, target,
                       space_key, fact_key, base_version, memory_id, revision
                   ) VALUES (?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (scope, run_id, target, fact_key) DO NOTHING""",
                (record_id, scope_key, cleaned.run_id, request_hash, payload, refs, request.target,
                 space_key, fact_key, request.base_version, memory_id, None if is_app else 1),
            )
            row = self.db.execute(
                "SELECT * FROM records WHERE scope=? AND run_id=? AND target=? AND fact_key=?",
                (scope_key, request.run_id, request.target, fact_key),
            ).fetchone()
            if row["request_hash"] != request_hash:
                raise HTTPException(409, "Run already has different capture evidence")
        return row

    def draft(self, row: sqlite3.Row) -> str:
        body = (self.staging / row["id"] / "review.md").read_text(encoding="utf-8")
        if digest(body) != row["draft_hash"]:
            raise ValueError("Candidate content changed after extraction")
        return body

    def transition(self, row: sqlite3.Row, before: str, after: str, error: str | None = None) -> bool:
        with self.db:
            cursor = self.db.execute(
                "UPDATE records SET status=?, error=? WHERE id=? AND scope=? AND space_key=? AND status=?",
                (after, error, row["id"], row["scope"], row["space_key"], before),
            )
        return cursor.rowcount == 1

    async def work(self) -> None:
        while True:
            row = self.db.execute(
                """SELECT * FROM records WHERE status IN ('QUEUED', 'PUBLISHING')
                   AND (target='agent' OR ?) ORDER BY rowid LIMIT 1""",
                (self.app_enabled,),
            ).fetchone()
            if row is None:
                await asyncio.sleep(0.1)
                continue
            if row["status"] == "QUEUED":
                self.transition(row, "QUEUED", "EXTRACTING")
                try:
                    await self.capture(row)
                except Exception as exc:
                    log.warning("Capture job failed (%s)", type(exc).__name__)
                    self.transition(row, "EXTRACTING", "FAILED", "capture_failed")
            else:
                try:
                    await self.publish(row)
                except Exception as exc:
                    log.warning("Publish job failed (%s)", type(exc).__name__)
                    self.transition(row, "PUBLISHING", "FAILED", "publish_failed")

    async def capture(self, row: sqlite3.Row) -> None:
        request = CaptureRequest.model_validate_json(row["payload"])
        can_capture = any(
            grant.scope == request.scope and (request.target == "agent" or grant.write_app)
            for agent in self.access.agents for grant in agent.grants
        )
        if not can_capture:
            self.transition(row, "EXTRACTING", "FAILED", "capture_not_authorized")
            return
        stage = self.staging / row["id"]
        body = render_capture(request)
        if self.settings.extract_with_llm:
            async with asyncio.timeout(120):
                cards = await self.provider.extract(
                    stage, session_id=request.session_id, request_id=row["id"],
                    messages=[{"name": "sre", "role": "user", "content": body}],
                )
            body = "\n\n".join(clean_summary(card.content) for card in cards).strip()
        status = "NO_CANDIDATE"
        if body:
            stage.mkdir(mode=0o700, parents=True, exist_ok=True)
            pending = stage / "review.tmp"
            pending.write_text(body, encoding="utf-8")
            pending.replace(stage / "review.md")
            status = "PENDING_REVIEW"
        with self.db:
            self.db.execute(
                """UPDATE records SET status=?, draft_hash=?, payload=NULL
                   WHERE id=? AND scope=? AND space_key=? AND status='EXTRACTING'""",
                (status, digest(body) if body else None, row["id"], row["scope"], row["space_key"]),
            )

    async def publish(self, row: sqlite3.Row) -> None:
        record_id = row["id"]
        body = self.draft(row)
        space = app_space(row)
        if not self.can_publish(row, space):
            self.transition(row, "PUBLISHING", "FAILED", "publish_not_authorized")
            return
        async with asyncio.timeout(30):
            path = memory_path(row)
            probe = index_probe(record_id)
            if space is None:
                await self.write_and_index(self.provider, path, body, probe, record_id)
            else:
                async with self.apps.use(space.tenant_id, space.app_id, space.env, create=True) as provider:
                    await self.write_and_index(provider, path, body, probe, record_id)
        if not self.can_publish(row, space):
            self.transition(row, "PUBLISHING", "FAILED", "publish_not_authorized")
            return
        self.activate(row)

    async def write_and_index(self, provider: ReMeProvider, path: str, body: str, probe: str, record_id: str) -> None:
        await provider.publish(
            path, f"{body}\n\n{probe}\n", name=f"SRE diagnosis {record_id}",
            description="Reviewed SRE diagnostic experience",
        )
        while not await provider.is_indexed(path, probe=probe):
            await asyncio.sleep(0.25)

    def can_publish(self, row: sqlite3.Row, space: AppSpace | None) -> bool:
        reviewer = self.access.reviewers.get(row["reviewer_id"] or "legacy-reviewer")
        return reviewer is not None and reviewer.can_review(Scope.model_validate_json(row["scope"]), space)

    def active_app(self, memory_id: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM records WHERE memory_id=? AND target='app' AND status='ACTIVE'", (memory_id,),
        ).fetchone()

    def activate(self, row: sqlite3.Row) -> None:
        if row["target"] == "agent":
            self.transition(row, "PUBLISHING", "ACTIVE")
            return
        prior = self.active_app(row["memory_id"])
        if (prior["revision"] if prior else None) != row["base_version"]:
            self.transition(row, "PUBLISHING", "FAILED", "base_version_changed")
            return
        with self.db:
            if prior is not None:
                self.db.execute(
                    "UPDATE records SET status='SUPERSEDED' WHERE id=? AND space_key=? AND status='ACTIVE'",
                    (prior["id"], row["space_key"]),
                )
            cursor = self.db.execute(
                """UPDATE records SET status='ACTIVE' WHERE id=? AND scope=? AND space_key=?
                   AND revision=? AND status='PUBLISHING'""",
                (row["id"], row["scope"], row["space_key"], row["revision"]),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("APP publication lost its record")

    def review(self, row: sqlite3.Row, decision: str, reviewer: ReviewerAccess) -> sqlite3.Row:
        if row["status"] != "PENDING_REVIEW":
            if decision == "reject" and row["status"] == "REJECTED":
                return row
            if decision == "approve" and (
                row["status"] in {"PUBLISHING", "ACTIVE", "DISABLED", "SUPERSEDED"}
                or (row["status"] == "FAILED" and row["reviewer_id"] is not None)
                or row["error"] == "publish_failed"
            ):
                return row
            raise HTTPException(409, "Candidate is not pending review")
        if decision == "reject":
            self.transition(row, "PENDING_REVIEW", "REJECTED")
            return self.get(row["id"])

        revision = row["revision"]
        if row["target"] == "app":
            prior = self.active_app(row["memory_id"])
            if (prior["revision"] if prior else None) != row["base_version"]:
                raise HTTPException(409, "APP fact base version has changed")
            if prior is not None and prior["draft_hash"] == row["draft_hash"]:
                raise HTTPException(409, "This APP fact content is already active")
            publishing = self.db.execute(
                "SELECT id FROM records WHERE memory_id=? AND target='app' AND status='PUBLISHING'",
                (row["memory_id"],),
            ).fetchone()
            if publishing is not None:
                raise HTTPException(409, "Another version of this APP fact is publishing")
            revision = self.db.execute(
                "SELECT COALESCE(MAX(revision), 0) + 1 FROM records WHERE target='app' AND memory_id=?",
                (row["memory_id"],),
            ).fetchone()[0]
        with self.db:
            self.db.execute(
                """UPDATE records SET status='PUBLISHING', reviewer_id=?, revision=?
                   WHERE id=? AND scope=? AND space_key=? AND status='PENDING_REVIEW'""",
                (reviewer.reviewer_id, revision, row["id"], row["scope"], row["space_key"]),
            )
        return self.get(row["id"])

    def disable(self, memory_id: str, reviewer: ReviewerAccess) -> sqlite3.Row:
        row = self.active_app(memory_id)
        if row is None:
            row = self.db.execute(
                """SELECT * FROM records WHERE target='app' AND memory_id=? AND status='DISABLED'
                   ORDER BY revision DESC LIMIT 1""",
                (memory_id,),
            ).fetchone()
        row = self.get_for_review(row["id"] if row else memory_id, reviewer)
        if row["target"] == "app" and row["memory_id"] != memory_id:
            raise HTTPException(404, "Record not found")
        if row["status"] != "DISABLED" and not self.transition(row, "ACTIVE", "DISABLED"):
            raise HTTPException(409, "Record is not active")
        return self.get(row["id"])

    async def search(
        self, query: str, rows: list[sqlite3.Row], space: AppSpace | None = None,
    ) -> list[tuple[sqlite3.Row, str]]:
        paths = {memory_path(row): row for row in rows}
        try:
            if space is None:
                hits = await self.provider.search(query, allowed_paths=paths.keys(), limit=12)
            else:
                async with self.apps.use(space.tenant_id, space.app_id, space.env) as provider:
                    hits = await provider.search(query, allowed_paths=paths.keys(), limit=12) if provider else []
        except Exception as exc:
            log.warning("Recall degraded (%s)", type(exc).__name__)
            return []
        return [(paths[hit.path], hit.text) for hit in hits if hit.path in paths]

    async def recall(self, request: RecallRequest, agent: AgentAccess) -> RecallResponse:
        grant = agent.grant(request.scope)
        query = clean_summary(request.query)
        searches = []
        if grant.read_app:
            space = AppSpace.from_scope(grant.scope)
            rows = self.db.execute(
                "SELECT * FROM records WHERE target='app' AND space_key=? AND status='ACTIVE'",
                (space.model_dump_json(),),
            ).fetchall()
            if rows:
                searches.append(asyncio.create_task(self.search(query, rows, space)))
        agent_rows = self.db.execute(
            "SELECT * FROM records WHERE target='agent' AND scope=? AND status='ACTIVE'",
            (grant.scope.model_dump_json(),),
        ).fetchall()
        if agent_rows:
            searches.append(asyncio.create_task(self.search(query, agent_rows)))
        if not searches:
            return RecallResponse()
        done = set()
        try:
            done, _ = await asyncio.wait(searches, timeout=0.85)
        finally:
            pending = [task for task in searches if task not in done]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        items = []
        seen_ids = set()
        seen_content = set()
        ranked_hits = [hit for task in searches if task in done for hit in task.result()]
        for indexed, snippet in ranked_hits:
            current = self.get(indexed["id"])
            if current["memory_id"] in seen_ids or current["draft_hash"] in seen_content:
                continue
            if current["status"] != "ACTIVE" or current["revision"] != indexed["revision"]:
                continue
            text = snippet.replace(index_probe(current["id"]), "").strip()
            if not text:
                continue
            seen_ids.add(current["memory_id"])
            if current["draft_hash"]:
                seen_content.add(current["draft_hash"])
            items.append(RecallItem(
                memory_id=current["memory_id"], version=current["revision"], owner_type=current["target"], text=text,
                source_refs=json.loads(current["source_refs"]),
            ))
            if len(items) == 3:
                break
        return RecallResponse(items=items)


def job_status(row: sqlite3.Row) -> dict:
    status = {"job_id": row["id"], "status": row["status"], "error": row["error"]}
    if row["target"] == "app":
        status.update(owner_type="app", memory_id=row["memory_id"], version=row["revision"])
    return status


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    memory = MemoryService(settings)
    app = FastAPI(
        title="SRE Memory Service",
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=memory.lifespan,
    )
    authorization = Annotated[str | None, Header()]

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse(status_code=422, content={"detail": "Invalid request body or path"})

    @app.get("/healthz")
    async def health() -> dict:
        return {"status": "ready"}

    @app.post("/internal/memory/recall")
    async def recall(request: RecallRequest, authorization: authorization = None) -> RecallResponse:
        return await memory.recall(request, memory.access.agent(authorization))

    @app.post("/internal/memory/capture", status_code=202)
    async def capture(request: CaptureRequest, authorization: authorization = None) -> dict:
        return job_status(memory.enqueue(request, memory.access.agent(authorization)))

    @app.get("/memory/jobs/{record_id}")
    async def get_job(record_id: Identifier, authorization: authorization = None) -> dict:
        return job_status(memory.get_job(record_id, memory.access.agent(authorization)))

    @app.get("/memory/candidates/{record_id}")
    async def candidate(record_id: Identifier, authorization: authorization = None) -> dict:
        row = memory.get_for_review(record_id, memory.access.reviewer(authorization))
        if row["status"] != "PENDING_REVIEW":
            raise HTTPException(409, "Candidate is not pending review")
        try:
            body = memory.draft(row)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, "Candidate content is unavailable or changed") from exc
        candidate = {"id": record_id, "version": 1, "text": body, "source_refs": json.loads(row["source_refs"])}
        if row["target"] == "app":
            candidate.update(owner_type="app", fact_key=row["fact_key"], base_version=row["base_version"])
        return candidate

    @app.post("/memory/candidates/{record_id}/review", status_code=202)
    async def review(record_id: Identifier, request: ReviewRequest, authorization: authorization = None) -> dict:
        reviewer = memory.access.reviewer(authorization)
        row = memory.get_for_review(record_id, reviewer)
        return job_status(memory.review(row, request.decision, reviewer))

    @app.post("/memory/records/{record_id}/disable")
    async def disable(record_id: Identifier, authorization: authorization = None) -> dict:
        return job_status(memory.disable(record_id, memory.access.reviewer(authorization)))

    return app
