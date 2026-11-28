import asyncio
import json
import unittest

from agentscope.agent import Agent
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import HintBlock, TextBlock, UserMsg
from agentscope.model import ChatModelBase, ChatResponse
import httpx
from pydantic import BaseModel

from reme_local.middleware import MemoryServiceClient, SREMemoryMiddleware
from reme_local.schema import RecallResponse


SCOPE = {"tenant_id": "demo", "agent_id": "ops", "app_id": "checkout", "env": "test"}
QUESTION = "checkout 请求超时"


def memory_hints(messages):
    return [
        block.hint
        for message in messages
        for block in message.get_content_blocks()
        if isinstance(block, HintBlock) and block.source == "sre_memory"
    ]


class EmptyParameters(BaseModel):
    pass


class RecordingModel(ChatModelBase):
    def __init__(self):
        super().__init__(
            credential=None, model="offline", parameters=EmptyParameters(), stream=False,
        )
        self.formatter = OpenAIChatFormatter()
        self.hints = []
        self.wire_messages = []

    async def count_tokens(self, **kwargs):
        return 10

    async def __call__(self, messages, **kwargs):
        self.hints.append(memory_hints(messages))
        self.wire_messages.append(await self.formatter.format(messages))
        return ChatResponse(content=[TextBlock(text="诊断完成")], is_last=True)


class MiddlewareTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.deadline_cancelled = False
        self.http = httpx.AsyncClient(
            base_url="http://memory.test", transport=httpx.MockTransport(self.handle_request),
        )
        self.addAsyncCleanup(self.http.aclose)
        self.middleware = SREMemoryMiddleware(
            MemoryServiceClient(self.http, token="test-token"), timeout_seconds=0.05,
        )
        self.model = RecordingModel()
        self.agent = Agent(
            name="test-agent", model=self.model, system_prompt="系统诊断规则",
            middlewares=[self.middleware],
        )

    async def handle_request(self, request):
        self.assertEqual(request.url.path, "/internal/memory/recall")
        self.assertEqual(request.headers["Authorization"], "Bearer test-token")
        payload = json.loads(request.content)
        self.assertEqual(payload["scope"], SCOPE)
        self.assertEqual(payload["query"], QUESTION)
        run_id = payload["run_id"]
        self.requests.append(run_id)
        if run_id == "timeout":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.deadline_cancelled = True
                raise
        if run_id == "unavailable":
            return httpx.Response(503)
        if run_id == "malformed":
            return httpx.Response(200, json={"items": "invalid"})
        if run_id == "mixed":
            response = RecallResponse.model_validate({"items": [
                {
                    "memory_id": "memory-app",
                    "version": 2,
                    "owner_type": "app",
                    "text": "应用诊断经验",
                    "source_refs": [{"source_type": "tool", "source_id": "tool-app"}],
                },
                {
                    "memory_id": "memory-agent",
                    "version": 1,
                    "owner_type": "agent",
                    "text": "Agent 诊断经验",
                    "source_refs": [{"source_type": "session", "source_id": "session-agent"}],
                },
            ]})
            payload = response.model_dump(mode="json")
            self.assertEqual(payload["items"][0]["owner_type"], "app")
            self.assertNotIn("owner_type", payload["items"][1])
            self.assertEqual(payload["items"][1]["version"], 1)
            return httpx.Response(200, json=payload)
        return httpx.Response(200, json={"items": [{
            "memory_id": "memory-111",
            "version": 1,
            "text": "上次诊断证据，" * 300,
            "source_refs": [
                {"source_type": "session", "source_id": "session-111"},
                {"source_type": "tool", "source_id": "tool-111"},
            ],
            "extra_field": "ignored",
        }]})

    async def test_reply_and_stream_use_one_ephemeral_hint_per_run(self):
        user_msg = UserMsg(name="operator", content=QUESTION)
        with self.middleware.for_run(run_id="ordinary", query=QUESTION, scope=SCOPE):
            await self.agent.reply(user_msg)
            await self.agent.reply(user_msg)
        await self.agent.reply(user_msg)
        with self.middleware.for_run(run_id="stream", query=QUESTION, scope=SCOPE):
            events = [
                event async for event in self.agent.reply_stream(user_msg, yield_final_msg=True)
            ]

        self.assertEqual(events[-1].get_text_content(), "诊断完成")
        self.assertEqual(self.requests, ["ordinary", "stream"])
        self.assertEqual([len(hints) for hints in self.model.hints], [1, 0, 0, 1])
        self.assertEqual(memory_hints(self.agent.state.context), [])
        hint = self.model.hints[0][0]
        self.assertIn("memory-111 v1 | session:session-111, tool:tool-111 | owner:agent", hint)
        self.assertLessEqual(len(hint.encode()), 2000)
        self.assertGreater(len(hint.encode()), 1900)
        wire = self.model.wire_messages[0]
        self.assertEqual(wire[0]["role"], "system")
        self.assertEqual(wire[-1]["role"], "user")
        self.assertEqual(wire[-1]["content"][0]["text"], hint)

    async def test_mixed_owners_show_their_sources_and_published_versions(self):
        user_msg = UserMsg(name="operator", content=QUESTION)
        with self.middleware.for_run(run_id="mixed", query=QUESTION, scope=SCOPE):
            await self.agent.reply(user_msg)
            await self.agent.reply(user_msg)

        self.assertEqual(self.requests, ["mixed"])
        self.assertEqual([len(hints) for hints in self.model.hints], [1, 0])
        hint = self.model.hints[0][0]
        self.assertIn("memory-app v2 | tool:tool-app | owner:app", hint)
        self.assertIn("memory-agent v1 | session:session-agent | owner:agent", hint)

    async def test_unavailable_invalid_and_timed_out_memory_leave_diagnosis_running(self):
        user_msg = UserMsg(name="operator", content=QUESTION)
        for run_id in ("timeout", "unavailable", "malformed"):
            with self.subTest(run_id=run_id), self.middleware.for_run(
                run_id=run_id, query=QUESTION, scope=SCOPE,
            ):
                async with asyncio.timeout(2):
                    reply = await self.agent.reply(user_msg)
                self.assertEqual(reply.get_text_content(), "诊断完成")
        with self.middleware.for_run(run_id="unknown", query=QUESTION, scope={}):
            await self.agent.reply(user_msg)
        with self.middleware.for_run(run_id="empty-query", query=None, scope=SCOPE):
            await self.agent.reply(user_msg)

        self.assertTrue(self.deadline_cancelled)
        self.assertEqual(self.requests, ["timeout", "unavailable", "malformed"])
        self.assertEqual(self.model.hints, [[], [], [], [], []])
