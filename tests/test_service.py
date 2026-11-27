import asyncio
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import httpx

from reme_local.demo import QUERY, wait_for
from reme_local.service import DEMO_SCOPE, Settings, create_app


class DeploymentConfigTest(unittest.TestCase):
    def test_file_tokens_and_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            agent_file = Path(directory) / "agent"
            agent_file.write_text("fixture-agent\n", encoding="utf-8")
            with patch.dict(os.environ, {
                "MEMORY_AGENT_TOKEN_FILE": str(agent_file),
                "MEMORY_REVIEWER_TOKEN": "fixture-reviewer",
                "MEMORY_ENV": "staging",
                "MEMORY_DOCS_ENABLED": "0",
            }, clear=True):
                settings = Settings.from_env()
                self.assertEqual(settings.agent_token, "fixture-agent")
                self.assertEqual(settings.scope.env, "staging")
                self.assertNotIn("/openapi.json", {route.path for route in create_app(settings).routes})
                with patch.dict(os.environ, {"MEMORY_AGENT_TOKEN": "conflict"}):
                    with self.assertRaisesRegex(ValueError, "Set only one"):
                        Settings.from_env()


class ServiceRecoveryTest(unittest.IsolatedAsyncioTestCase):
    async def test_capture_publish_and_disable_survive_restart(self):
        agent = {"Authorization": "Bearer fixture-agent"}
        reviewer = {"Authorization": "Bearer fixture-reviewer"}
        scope = DEMO_SCOPE.model_dump()
        capture = {
            "run_id": "recovery-run", "session_id": "recovery-session", "scope": scope,
            "question": QUERY,
            "evidence": [{"source_id": "pool-metrics", "summary": "pgpool active 96/96"}],
        }
        recall = {"run_id": "later-run", "scope": scope, "query": QUERY}

        @asynccontextmanager
        async def open_service(settings):
            app = create_app(settings)
            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://memory.local") as client:
                    yield client

        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(Path(directory), "fixture-agent", "fixture-reviewer")
            async with open_service(settings) as client:
                response = await client.post("/internal/memory/capture", json=capture, headers=agent)
                job = response.raise_for_status().json()
                self.assertEqual(job["status"], "QUEUED")
                job_id = job["job_id"]

            review_url = f"/memory/candidates/{job_id}/review"
            async with open_service(settings) as client:
                await wait_for(client, agent, job_id, "PENDING_REVIEW")
                for _ in range(2):
                    response = await client.post(review_url, json={"decision": "approve", "version": 1}, headers=reviewer)
                    self.assertEqual(response.raise_for_status().json()["status"], "PUBLISHING")

            async with open_service(settings) as client:
                await wait_for(client, agent, job_id, "ACTIVE")

            async with open_service(settings) as client:
                async with asyncio.timeout(10):
                    while True:
                        response = await client.post("/internal/memory/recall", json=recall, headers=agent)
                        items = response.raise_for_status().json()["items"]
                        if items:
                            self.assertEqual(items[0]["memory_id"], job_id)
                            break
                        await asyncio.sleep(0.15)
                response = await client.post(f"/memory/records/{job_id}/disable", headers=reviewer)
                self.assertEqual(response.raise_for_status().json()["status"], "DISABLED")
                response = await client.post(review_url, json={"decision": "approve", "version": 1}, headers=reviewer)
                self.assertEqual(response.raise_for_status().json()["status"], "DISABLED")

            async with open_service(settings) as client:
                response = await client.post("/internal/memory/recall", json=recall, headers=agent)
                self.assertEqual(response.raise_for_status().json()["items"], [])
