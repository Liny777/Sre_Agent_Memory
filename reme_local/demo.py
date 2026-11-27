import argparse
import asyncio
import secrets
import tempfile
from pathlib import Path

import httpx
from agentscope.agent import Agent
from agentscope.credential import OpenAICredential
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import HintBlock, TextBlock, UserMsg
from agentscope.model import ChatModelBase, ChatResponse

from .middleware import MemoryServiceClient, SREMemoryMiddleware
from .schema import Scope
from .service import DEMO_SCOPE, Settings, create_app


QUERY = "checkout pgpool connection timeout 连接池耗尽"


class DemoModel(ChatModelBase):
    """Observe the actual AgentScope input without making a model API call."""

    def __init__(self) -> None:
        super().__init__(
            credential=OpenAICredential(api_key="offline-demo"), model="offline-demo",
            parameters=self.Parameters(), stream=False,
        )
        self.formatter = OpenAIChatFormatter()
        self.hints: list[list[str]] = []

    async def count_tokens(self, **kwargs) -> int:
        return 10

    async def _call_api(self, model_name, messages, tools=None, tool_choice=None, **kwargs):
        hints = [
            block.hint
            for message in messages
            for block in message.content
            if isinstance(block, HintBlock) and isinstance(block.hint, str)
        ]
        self.hints.append(hints)
        return ChatResponse(content=[TextBlock(text="本次诊断继续采集实时证据。")], is_last=True)


async def wait_for(client: httpx.AsyncClient, headers: dict, job_id: str, expected: str) -> None:
    async with asyncio.timeout(35):
        while True:
            response = await client.get(f"/memory/jobs/{job_id}", headers=headers)
            response.raise_for_status()
            job = response.json()
            if job["status"] == expected:
                return
            if job["status"] in {"FAILED", "NO_CANDIDATE", "REJECTED", "DISABLED"}:
                raise RuntimeError(f"Expected {expected}, got {job['status']} ({job['error']})")
            await asyncio.sleep(0.15)


async def smoke(client: httpx.AsyncClient, agent_token: str, reviewer_token: str, scope: Scope = DEMO_SCOPE) -> None:
    scope_data = scope.model_dump()
    agent_headers = {"Authorization": f"Bearer {agent_token}"}
    reviewer_headers = {"Authorization": f"Bearer {reviewer_token}"}
    suffix = secrets.token_hex(5)
    capture = {
        "run_id": f"diagnosis-{suffix}", "session_id": f"session-{suffix}", "scope": scope_data,
        "question": QUERY,
        "evidence": [{"source_id": "tool-db-metrics", "summary": "pgpool active 96/96，checkout 请求等待超过 3 秒。password=fixture-secret"}],
        "verified_root_cause": "已用指标确认 checkout 连接池容量达到上限。",
    }
    recall = {"run_id": f"followup-{suffix}", "query": QUERY, "scope": scope_data}

    first = await client.post("/internal/memory/capture", json=capture, headers=agent_headers)
    first.raise_for_status()
    job_id = first.json()["job_id"]
    replay = await client.post("/internal/memory/capture", json=capture, headers=agent_headers)
    assert replay.json()["job_id"] == job_id
    conflict = await client.post(
        "/internal/memory/capture", json={**capture, "question": "different question"}, headers=agent_headers,
    )
    assert conflict.status_code == 409
    await wait_for(client, agent_headers, job_id, "PENDING_REVIEW")
    candidate_url = f"/memory/candidates/{job_id}"
    assert (await client.get(candidate_url, headers=agent_headers)).status_code == 401
    candidate = (await client.get(candidate_url, headers=reviewer_headers)).raise_for_status().json()
    assert "[REDACTED]" in candidate["text"] and "fixture-secret" not in candidate["text"]
    before = (await client.post("/internal/memory/recall", json=recall, headers=agent_headers)).raise_for_status()
    assert all(item["memory_id"] != job_id for item in before.json()["items"])
    print("1. 异步候选已生成并脱敏，重复提交复用任务，待审内容未被召回")

    review = await client.post(
        f"{candidate_url}/review", json={"decision": "approve", "version": candidate["version"]},
        headers=reviewer_headers,
    )
    assert review.raise_for_status().json()["status"] == "PUBLISHING"
    await wait_for(client, agent_headers, job_id, "ACTIVE")
    forbidden = await client.post(
        "/internal/memory/recall",
        json={**recall, "scope": {**scope_data, "env": "other" if scope.env != "other" else "test"}}, headers=agent_headers,
    )
    assert forbidden.status_code == 403
    recalled = (await client.post("/internal/memory/recall", json=recall, headers=agent_headers)).raise_for_status().json()
    item = next(item for item in recalled["items"] if item["memory_id"] == job_id)
    assert item["version"] == 1 and {ref["source_type"] for ref in item["source_refs"]} == {"session", "tool"}
    assert "remeprobe" not in item["text"]
    print("2. 审核通过后，真实 ReMe 索引可检索指定版本，越权环境无法召回")

    middleware = SREMemoryMiddleware(MemoryServiceClient(client, token=agent_token))
    model = DemoModel()
    agent = Agent(name="sre-demo", system_prompt="以当前工具证据为准。", model=model, middlewares=[middleware])
    with middleware.for_run(run_id=recall["run_id"], query=QUERY, scope=scope):
        await agent.reply(UserMsg(name="sre", content=[TextBlock(text=QUERY)]))
        async for _ in agent.reply_stream(UserMsg(name="sre", content=[TextBlock(text="继续诊断")])):
            pass
    assert any(job_id in hint for hint in model.hints[0]), model.hints
    assert not any(job_id in hint for call in model.hints[1:] for hint in call), model.hints
    print("3. AgentScope 普通与流式入口完成推理，同一任务只注入一次历史参考")

    disabled = await client.post(f"/memory/records/{job_id}/disable", headers=reviewer_headers)
    assert disabled.raise_for_status().json()["status"] == "DISABLED"
    after = (await client.post("/internal/memory/recall", json=recall, headers=agent_headers)).raise_for_status()
    assert all(item["memory_id"] != job_id for item in after.json()["items"])
    print("4. 停用即时生效，历史索引残留也无法召回该版本")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic SRE memory integration demo")
    parser.add_argument("--base-url", help="Use a standalone local service and the configured tokens")
    args = parser.parse_args()
    if args.base_url:
        settings = Settings.from_env()
        async with httpx.AsyncClient(base_url=args.base_url, trust_env=False) as client:
            await smoke(client, settings.agent_token, settings.reviewer_token, settings.scope)
        return

    with tempfile.TemporaryDirectory(prefix="sre-memory-demo-") as directory:
        settings = Settings(Path(directory), secrets.token_urlsafe(), secrets.token_urlsafe())
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://memory.local") as client:
                await smoke(client, settings.agent_token, settings.reviewer_token)


if __name__ == "__main__":
    asyncio.run(main())
