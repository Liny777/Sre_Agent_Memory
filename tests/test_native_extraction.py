"""Integration check for ReMe Auto Memory against a synthetic loopback model."""

import asyncio
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx

from reme_local.demo import wait_for
from reme_local.provider import ReMeProvider
from reme_local.service import DEMO_SCOPE, Settings, create_app


class _SyntheticModel(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        if self.headers.get("Authorization") != "Bearer loopback-test-value":
            self.send_error(401, "Expected fixture credential")
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "fixture-secret" in json.dumps(request["messages"]):
            self.send_error(400, "Fixture secret reached the model")
            return
        self.server.calls.append(request["model"])
        if any(message.get("role") == "tool" for message in request["messages"]):
            delta = {"role": "assistant", "content": "Recorded the synthetic example."}
            finish = "stop"
        else:
            tool = next(
                item["function"]["name"] for item in request["tools"]
                if item["function"]["name"].endswith("daily_write")
            )
            args = {
                "name": "synthetic-pool-check",
                "description": "A synthetic diagnosis example",
                "session_id": "synthetic-session",
                "content": "# Pool check\n\nCompare pool occupancy with its configured limit.",
            }
            delta = {
                "role": "assistant",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_synthetic_01",
                    "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(args)},
                }],
            }
            finish = "tool_calls"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for payload, reason in ((delta, None), ({}, finish)):
            chunk = {
                "id": "chatcmpl-synthetic",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "synthetic",
                "choices": [{"index": 0, "delta": payload, "finish_reason": reason}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, format, *args) -> None:
        pass


class NativeExtractionTest(unittest.IsolatedAsyncioTestCase):
    async def test_staged_auto_memory_and_exact_retry(self) -> None:
        with ThreadingHTTPServer(("127.0.0.1", 0), _SyntheticModel) as server:
            server.calls = []
            serving = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            serving.start()
            try:
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    key_file = root / "model_key"
                    key_file.write_text("loopback-test-value\n", encoding="utf-8")
                    with patch.dict(os.environ, {
                        "LLM_BACKEND": "openai",
                        "LLM_MODEL_NAME": "synthetic",
                        "LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                        "LLM_API_KEY": "",
                        "LLM_API_KEY_FILE": str(key_file),
                        "NO_PROXY": "127.0.0.1,localhost",
                        "no_proxy": "127.0.0.1,localhost",
                    }):
                        async with asyncio.timeout(15):
                            await self._assert_staged_extraction(root, server.calls)
                            await self._assert_service_extraction(root / "api", server.calls)
            finally:
                server.shutdown()
                serving.join()

    async def _assert_staged_extraction(self, root: Path, calls: list[str]) -> None:
        stage = root / "staging" / "job-1"
        provider = ReMeProvider(root / "published", staging_root=stage.parent, extraction_enabled=True)
        await provider.start()
        try:
            args = {
                "session_id": "synthetic-session",
                "request_id": "synthetic-request",
                "messages": [{"name": "sre", "role": "user", "content": "Synthetic pool diagnosis."}],
            }
            cards = await provider.extract(stage, **args)
            self.assertEqual(len(cards), 1)
            self.assertIn("Compare pool occupancy", cards[0].content)
            self.assertEqual(cards[0].source_conversation, "[[session/dialog/synthetic-session.jsonl]]")
            self.assertTrue((stage / cards[0].path).is_file())
            self.assertTrue((stage / "session/dialog/synthetic-session.jsonl").is_file())
            self.assertEqual(list((root / "published").rglob("*.md")), [])
            self.assertEqual(calls, ["synthetic", "synthetic"])

            self.assertEqual(await provider.extract(stage, **args), cards)
            empty = await provider.extract(
                stage.parent / "job-2", session_id="empty", request_id="empty", messages=[],
            )
            self.assertEqual(empty, [])
            self.assertEqual(calls, ["synthetic", "synthetic"])
        finally:
            await provider.close()

    async def _assert_service_extraction(self, directory: Path, calls: list[str]) -> None:
        settings = Settings(directory, "fixture-agent", "fixture-reviewer", extract_with_llm=True)
        app = create_app(settings)
        agent = {"Authorization": "Bearer fixture-agent"}
        reviewer = {"Authorization": "Bearer fixture-reviewer"}
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://memory.local") as client:
                response = await client.post("/internal/memory/capture", headers=agent, json={
                    "run_id": "synthetic-run", "session_id": "synthetic-session", "scope": DEMO_SCOPE.model_dump(),
                    "question": "Pool timeout", "evidence": [{"source_id": "pool-read", "summary": "password=fixture-secret"}],
                })
                job_id = response.raise_for_status().json()["job_id"]
                await wait_for(client, agent, job_id, "PENDING_REVIEW")
                response = await client.get(f"/memory/candidates/{job_id}", headers=reviewer)
                self.assertIn("Compare pool occupancy", response.raise_for_status().json()["text"])
                self.assertEqual(calls, ["synthetic"] * 4)
