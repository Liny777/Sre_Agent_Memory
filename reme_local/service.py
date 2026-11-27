import asyncio
import fcntl
import hashlib
import json
import logging
import os
import secrets
import sqlite3
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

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

    @classmethod
    def from_env(cls) -> "Settings":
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
        )


_SCHEMA = """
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
    UNIQUE (scope, run_id)
);
CREATE INDEX IF NOT EXISTS records_scope_status ON records (scope, status);
"""


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def memory_path(record_id: str) -> str:
    return f"daily/sre/{record_id}/v1.md"


def index_probe(record_id: str) -> str:
    return f"remeprobe{record_id}"


class MemoryService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.scope_key = settings.scope.model_dump_json()
        self.root = settings.data_dir.resolve()
        self.staging = self.root / "staging"
        self.provider = ReMeProvider(
            self.root / "published", staging_root=self.staging,
            extraction_enabled=settings.extract_with_llm,
        )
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
                self.db.executescript(_SCHEMA)
                with self.db:
                    self.db.execute(
                        "UPDATE records SET status='QUEUED' WHERE scope=? AND status='EXTRACTING'",
                        (self.scope_key,),
                    )
                await self.provider.start()
                worker = asyncio.create_task(self.work())
                try:
                    yield
                finally:
                    worker.cancel()
                    with suppress(asyncio.CancelledError):
                        await worker
                    await self.provider.close()
            finally:
                self.db.close()

    def check_scope(self, scope: Scope) -> None:
        if scope != self.settings.scope:
            raise HTTPException(403, "Scope is not authorized")

    def get(self, record_id: str) -> sqlite3.Row:
        row = self.db.execute(
            "SELECT * FROM records WHERE id=? AND scope=?", (record_id, self.scope_key),
        ).fetchone()
        if row is None:
            raise HTTPException(404, "Record not found")
        return row

    def enqueue(self, request: CaptureRequest) -> sqlite3.Row:
        self.check_scope(request.scope)
        cleaned = clean_capture(request)
        payload = cleaned.model_dump_json()
        request_hash = digest(payload)
        refs = json.dumps([ref.model_dump() for ref in source_refs(cleaned)])
        with self.db:
            self.db.execute(
                """INSERT INTO records (id, scope, run_id, request_hash, payload, source_refs, status)
                   VALUES (?, ?, ?, ?, ?, ?, 'QUEUED') ON CONFLICT (scope, run_id) DO NOTHING""",
                (uuid.uuid4().hex, self.scope_key, cleaned.run_id, request_hash, payload, refs),
            )
            row = self.db.execute(
                "SELECT * FROM records WHERE scope=? AND run_id=?",
                (self.scope_key, request.run_id),
            ).fetchone()
            if row["request_hash"] != request_hash:
                raise HTTPException(409, "Run already has different capture evidence")
        return row

    def draft(self, row: sqlite3.Row) -> str:
        body = (self.staging / row["id"] / "review.md").read_text(encoding="utf-8")
        if digest(body) != row["draft_hash"]:
            raise ValueError("Candidate content changed after extraction")
        return body

    def transition(self, record_id: str, before: str, after: str, error: str | None = None) -> bool:
        with self.db:
            cursor = self.db.execute(
                "UPDATE records SET status=?, error=? WHERE id=? AND scope=? AND status=?",
                (after, error, record_id, self.scope_key, before),
            )
        return cursor.rowcount == 1

    async def work(self) -> None:
        while True:
            row = self.db.execute(
                """SELECT * FROM records WHERE scope=? AND status IN ('QUEUED', 'PUBLISHING')
                   ORDER BY rowid LIMIT 1""",
                (self.scope_key,),
            ).fetchone()
            if row is None:
                await asyncio.sleep(0.1)
                continue
            record_id = row["id"]
            if row["status"] == "QUEUED":
                self.transition(record_id, "QUEUED", "EXTRACTING")
                try:
                    await self.capture(row)
                except Exception as exc:
                    log.warning("Capture job failed (%s)", type(exc).__name__)
                    self.transition(record_id, "EXTRACTING", "FAILED", "capture_failed")
            else:
                try:
                    await self.publish(row)
                except Exception as exc:
                    log.warning("Publish job failed (%s)", type(exc).__name__)
                    self.transition(record_id, "PUBLISHING", "FAILED", "publish_failed")

    async def capture(self, row: sqlite3.Row) -> None:
        request = CaptureRequest.model_validate_json(row["payload"])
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
                "UPDATE records SET status=?, draft_hash=?, payload=NULL WHERE id=? AND status='EXTRACTING'",
                (status, digest(body) if body else None, row["id"]),
            )

    async def publish(self, row: sqlite3.Row) -> None:
        record_id = row["id"]
        body = self.draft(row)
        path = memory_path(record_id)
        probe = index_probe(record_id)
        async with asyncio.timeout(30):
            await self.provider.publish(
                path, f"{body}\n\n{probe}\n", name=f"SRE diagnosis {record_id}",
                description="Reviewed SRE diagnostic experience",
            )
            while not await self.provider.is_indexed(path, probe=probe):
                await asyncio.sleep(0.25)
        self.transition(record_id, "PUBLISHING", "ACTIVE")

    async def recall(self, request: RecallRequest) -> RecallResponse:
        self.check_scope(request.scope)
        rows = self.db.execute(
            "SELECT * FROM records WHERE scope=? AND status='ACTIVE'", (self.scope_key,),
        ).fetchall()
        paths = {memory_path(row["id"]): row for row in rows}
        if not paths:
            return RecallResponse()
        try:
            async with asyncio.timeout(0.9):
                hits = await self.provider.search(clean_summary(request.query), allowed_paths=paths.keys(), limit=12)
        except Exception as exc:
            log.warning("Recall degraded (%s)", type(exc).__name__)
            return RecallResponse()

        items = []
        seen = set()
        for hit in hits:
            indexed = paths.get(hit.path)
            if indexed is None or hit.path in seen:
                continue
            current = self.get(indexed["id"])
            if current["status"] != "ACTIVE":
                continue
            text = hit.text.replace(index_probe(current["id"]), "").strip()
            if not text:
                continue
            seen.add(hit.path)
            items.append(RecallItem(
                memory_id=current["id"], text=text,
                source_refs=json.loads(current["source_refs"]),
            ))
            if len(items) == 3:
                break
        return RecallResponse(items=items)


def job_status(row: sqlite3.Row) -> dict:
    return {"job_id": row["id"], "status": row["status"], "error": row["error"]}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    tokens = (settings.agent_token, settings.reviewer_token)
    if len(set(tokens)) != 2 or any(not token or any(char.isspace() for char in token) for token in tokens):
        raise ValueError("Configure distinct agent and reviewer tokens without whitespace")
    memory = MemoryService(settings)
    app = FastAPI(
        title="SRE Memory Service",
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=memory.lifespan,
    )
    authorization = Annotated[str | None, Header()]

    def require(header: str | None, expected: str) -> None:
        if header is None or not secrets.compare_digest(header.encode(), f"Bearer {expected}".encode()):
            raise HTTPException(401, "Invalid local service token", headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse(status_code=422, content={"detail": "Invalid request body or path"})

    @app.get("/healthz")
    async def health() -> dict:
        return {"status": "ready"}

    @app.post("/internal/memory/recall")
    async def recall(request: RecallRequest, authorization: authorization = None) -> RecallResponse:
        require(authorization, settings.agent_token)
        return await memory.recall(request)

    @app.post("/internal/memory/capture", status_code=202)
    async def capture(request: CaptureRequest, authorization: authorization = None) -> dict:
        require(authorization, settings.agent_token)
        return job_status(memory.enqueue(request))

    @app.get("/memory/jobs/{record_id}")
    async def get_job(record_id: Identifier, authorization: authorization = None) -> dict:
        require(authorization, settings.agent_token)
        return job_status(memory.get(record_id))

    @app.get("/memory/candidates/{record_id}")
    async def candidate(record_id: Identifier, authorization: authorization = None) -> dict:
        require(authorization, settings.reviewer_token)
        row = memory.get(record_id)
        if row["status"] != "PENDING_REVIEW":
            raise HTTPException(409, "Candidate is not pending review")
        try:
            body = memory.draft(row)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, "Candidate content is unavailable or changed") from exc
        return {"id": record_id, "version": 1, "text": body, "source_refs": json.loads(row["source_refs"])}

    @app.post("/memory/candidates/{record_id}/review", status_code=202)
    async def review(record_id: Identifier, request: ReviewRequest, authorization: authorization = None) -> dict:
        require(authorization, settings.reviewer_token)
        row = memory.get(record_id)
        target = "PUBLISHING" if request.decision == "approve" else "REJECTED"
        if memory.transition(record_id, "PENDING_REVIEW", target):
            return job_status(memory.get(record_id))
        if target == "REJECTED" and row["status"] == "REJECTED":
            return job_status(row)
        if target == "PUBLISHING" and (
            row["status"] in {"PUBLISHING", "ACTIVE", "DISABLED"} or row["error"] == "publish_failed"
        ):
            return job_status(row)
        raise HTTPException(409, "Candidate is not pending review")

    @app.post("/memory/records/{record_id}/disable")
    async def disable(record_id: Identifier, authorization: authorization = None) -> dict:
        require(authorization, settings.reviewer_token)
        row = memory.get(record_id)
        if row["status"] != "DISABLED" and not memory.transition(record_id, "ACTIVE", "DISABLED"):
            raise HTTPException(409, "Record is not active")
        return job_status(memory.get(record_id))

    return app
