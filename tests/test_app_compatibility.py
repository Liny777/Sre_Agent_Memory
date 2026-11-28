import asyncio
import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from reme_local.access import LocalPolicy
from reme_local.demo import QUERY, wait_for
from reme_local.service import DEMO_SCOPE, Settings, create_app


@asynccontextmanager
async def open_service(settings: Settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://memory.local") as client:
            yield client


class AppCompatibilityTest(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_publication_and_capture_id_survive_sqlite_migration(self):
        scope = DEMO_SCOPE.model_dump()
        request = {
            "run_id": "legacy-run", "session_id": "legacy-session", "scope": scope,
            "question": QUERY, "evidence": [{"source_id": "pool", "summary": "pgpool exhausted"}],
        }
        old_payload = json.dumps({**request, "verified_root_cause": None}, ensure_ascii=False, separators=(",", ":"))
        refs = json.dumps([{"source_type": "session", "source_id": "legacy-session"}])
        agent = {"Authorization": "Bearer original-agent"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy_file = root / "published/daily/sre/legacy-id/v1.md"
            legacy_file.parent.mkdir(parents=True)
            legacy_file.write_text(f"# Evidence\n\n{QUERY}\n", encoding="utf-8")
            with sqlite3.connect(root / "memory.sqlite3") as db:
                db.execute("""CREATE TABLE records (
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, run_id TEXT NOT NULL,
                    request_hash TEXT NOT NULL, payload TEXT, source_refs TEXT NOT NULL,
                    status TEXT NOT NULL, draft_hash TEXT, error TEXT, UNIQUE(scope, run_id)
                )""")
                db.execute("CREATE INDEX records_scope_status ON records(scope, status)")
                db.execute("INSERT INTO records VALUES (?, ?, ?, ?, NULL, ?, 'ACTIVE', NULL, NULL)", (
                    "legacy-id", DEMO_SCOPE.model_dump_json(), "legacy-run",
                    hashlib.sha256(old_payload.encode()).hexdigest(), refs,
                ))
            settings = Settings(root, "original-agent", "original-reviewer")
            async with open_service(settings) as client:
                replay = await client.post("/internal/memory/capture", json=request, headers=agent)
                self.assertEqual(replay.raise_for_status().json(), {"job_id": "legacy-id", "status": "ACTIVE", "error": None})
                async with asyncio.timeout(10):
                    while True:
                        recall = await client.post("/internal/memory/recall", json={
                            "run_id": "new-run", "query": QUERY, "scope": scope,
                        }, headers=agent)
                        records = recall.raise_for_status().json()["items"]
                        if records:
                            break
                        await asyncio.sleep(0.15)
                record = records[0]
                self.assertEqual(record["memory_id"], "legacy-id")
                self.assertNotIn("owner_type", record)
            self.assertTrue(legacy_file.is_file())
            self.assertFalse((root / "tenants").exists())

    async def test_reviewer_reassignment_blocks_a_pending_publish_after_restart(self):
        scope = DEMO_SCOPE.model_dump()
        space = {key: value for key, value in scope.items() if key != "agent_id"}
        agent = {"Authorization": "Bearer app-agent"}
        old_reviewer = {"Authorization": "Bearer old-owner"}

        def settings_for(directory, owner):
            policy = LocalPolicy.model_validate({
                "agents": [{"token": "app-agent", "grants": [{"scope": scope, "write_app": True}]}],
                "reviewers": [{"reviewer_id": owner, "token": owner, "app_spaces": [space]}],
            })
            return Settings(Path(directory), "original-agent", "original-reviewer", policy=policy)

        with tempfile.TemporaryDirectory() as directory:
            async with open_service(settings_for(directory, "old-owner")) as client:
                response = await client.post("/internal/memory/capture", headers=agent, json={
                    "run_id": "reassignment", "session_id": "session", "scope": scope,
                    "question": QUERY, "evidence": [{"source_id": "pool", "summary": "Verified pool size"}],
                    "target": "app", "fact_key": "pool-size",
                })
                job = response.raise_for_status().json()["job_id"]
                await wait_for(client, agent, job, "PENDING_REVIEW")
                review_url = f"/memory/candidates/{job}/review"
                approval = {"decision": "approve", "version": 1}
                review = await client.post(review_url, headers=old_reviewer, json=approval)
                self.assertEqual(review.raise_for_status().json()["status"], "PUBLISHING")

            legacy_settings = Settings(Path(directory), "original-agent", "original-reviewer")
            async with open_service(legacy_settings):
                await asyncio.sleep(0.25)
                with sqlite3.connect(Path(directory) / "memory.sqlite3") as db:
                    status = db.execute("SELECT status FROM records WHERE id=?", (job,)).fetchone()[0]
                self.assertEqual(status, "PUBLISHING")

            async with open_service(settings_for(directory, "new-owner")) as client:
                await wait_for(client, agent, job, "FAILED")
                result = await client.get(f"/memory/jobs/{job}", headers=agent)
                self.assertEqual(result.raise_for_status().json()["error"], "publish_not_authorized")
                denied = await client.post(review_url, headers=old_reviewer, json=approval)
                self.assertEqual(denied.status_code, 401)
            self.assertFalse((Path(directory) / "tenants").exists())
