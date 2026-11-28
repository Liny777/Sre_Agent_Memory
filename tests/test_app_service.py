import tempfile
import unittest
from pathlib import Path

import httpx

from reme_local.access import AgentAccess, AgentGrant, AppSpace, LocalPolicy, ReviewerAccess
from reme_local.demo import wait_for
from reme_local.schema import Scope
from reme_local.service import Settings, create_app


AGENT_A = Scope(tenant_id="tenant", agent_id="alpha", app_id="checkout", env="test")
AGENT_B = AGENT_A.model_copy(update={"agent_id": "beta"})
B_OTHER_APP = AGENT_B.model_copy(update={"app_id": "fulfillment"})
B_OTHER_ENV = AGENT_B.model_copy(update={"env": "prod"})
OTHER_TENANT = AGENT_B.model_copy(update={"tenant_id": "other-tenant"})
QUERY = "checkout pgpool connection timeout"
FACT_KEY = "checkout-pool-capacity"
AGENT_A_TOKEN = "fixture-alpha"
AGENT_B_TOKEN = "fixture-beta"
OTHER_TENANT_TOKEN = "fixture-other-tenant"
APP_REVIEWER_TOKEN = "fixture-checkout-reviewer"
DEFAULT_AGENT_TOKEN = "fixture-default-agent"
DEFAULT_REVIEWER_TOKEN = "fixture-default-reviewer"


def headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class AppMemoryServiceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = self.root / "tenants" / "tenant" / "apps" / "checkout" / "test"
        policy = LocalPolicy(
            agents=[
                AgentAccess(token=AGENT_A_TOKEN, grants=[AgentGrant(
                    scope=AGENT_A, read_app=True, write_app=True,
                )]),
                AgentAccess(token=AGENT_B_TOKEN, grants=[
                    AgentGrant(scope=AGENT_B, read_app=True, write_app=True),
                    AgentGrant(scope=B_OTHER_APP, read_app=True),
                    AgentGrant(scope=B_OTHER_ENV, read_app=True),
                ]),
                AgentAccess(token=OTHER_TENANT_TOKEN, grants=[
                    AgentGrant(scope=OTHER_TENANT, read_app=True),
                ]),
            ],
            reviewers=[ReviewerAccess(
                reviewer_id="checkout-reviewer", token=APP_REVIEWER_TOKEN,
                app_spaces=[AppSpace.from_scope(AGENT_A)],
            )],
        )
        app = create_app(Settings(
            self.root, DEFAULT_AGENT_TOKEN, DEFAULT_REVIEWER_TOKEN, scope=AGENT_A, policy=policy,
        ))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://memory.test",
        ))

    async def capture(self, scope: Scope, token: str, run_id: str, summary: str, **target):
        return await self.client.post("/internal/memory/capture", headers=headers(token), json={
            "run_id": run_id, "session_id": f"session-{run_id}", "scope": scope.model_dump(),
            "question": QUERY,
            "evidence": [{"source_id": f"metrics-{run_id}", "summary": summary}],
            **target,
        })

    async def approve(self, job_id: str, token: str = APP_REVIEWER_TOKEN):
        return await self.client.post(
            f"/memory/candidates/{job_id}/review", headers=headers(token),
            json={"decision": "approve", "version": 1},
        )

    async def recall(self, scope: Scope, token: str):
        result = await self.client.post("/internal/memory/recall", headers=headers(token), json={
            "run_id": "followup", "scope": scope.model_dump(), "query": QUERY,
        })
        return result.raise_for_status().json()["items"]

    async def test_app_shares_only_with_granted_peers_after_review(self):
        app_target = {"target": "app", "fact_key": FACT_KEY}
        summary = "pgpool connection timeout after capacity reached 96."
        unauthorized = await self.capture(AGENT_A, DEFAULT_AGENT_TOKEN, "same-run", summary, **app_target)
        self.assertEqual(unauthorized.status_code, 403)

        shared = (await self.capture(AGENT_A, AGENT_A_TOKEN, "same-run", summary, **app_target)).raise_for_status().json()
        replay = (await self.capture(AGENT_A, AGENT_A_TOKEN, "same-run", summary, **app_target)).raise_for_status().json()
        private = (await self.capture(
            AGENT_A, AGENT_A_TOKEN, "same-run", "pgpool connection timeout on a private canary.",
        )).raise_for_status().json()
        app_job = shared["job_id"]
        private_job = private["job_id"]
        self.assertEqual(replay["job_id"], app_job)
        self.assertNotEqual(app_job, private_job)
        for job_id in (app_job, private_job):
            await wait_for(self.client, headers(AGENT_A_TOKEN), job_id, "PENDING_REVIEW")

        candidate = await self.client.get(
            f"/memory/candidates/{app_job}", headers=headers(DEFAULT_REVIEWER_TOKEN),
        )
        self.assertEqual(candidate.status_code, 404)
        self.assertEqual((await self.approve(app_job, DEFAULT_REVIEWER_TOKEN)).status_code, 404)
        peer_job = await self.client.get(f"/memory/jobs/{app_job}", headers=headers(AGENT_B_TOKEN))
        self.assertEqual(peer_job.status_code, 404)
        self.assertEqual(await self.recall(AGENT_B, AGENT_B_TOKEN), [])
        self.assertTrue((self.root / "staging" / app_job / "review.md").is_file())
        self.assertFalse(self.workspace.exists())

        self.assertEqual((await self.approve(app_job)).raise_for_status().json()["status"], "PUBLISHING")
        (await self.approve(private_job, DEFAULT_REVIEWER_TOKEN)).raise_for_status()
        for job_id in (app_job, private_job):
            await wait_for(self.client, headers(AGENT_A_TOKEN), job_id, "ACTIVE")

        memory_id = shared["memory_id"]
        self.assertTrue((self.workspace / "daily" / "sre" / memory_id / "v1.md").is_file())
        alpha = await self.recall(AGENT_A, AGENT_A_TOKEN)
        self.assertEqual({item["memory_id"] for item in alpha}, {memory_id, private_job})
        self.assertNotIn("owner_type", next(item for item in alpha if item["memory_id"] == private_job))
        beta = await self.recall(AGENT_B, AGENT_B_TOKEN)
        self.assertEqual([(item["memory_id"], item["owner_type"], item["version"]) for item in beta],
                         [(memory_id, "app", 1)])
        self.assertEqual(beta[0]["source_refs"], [
            {"source_type": "session", "source_id": "session-same-run"},
            {"source_type": "tool", "source_id": "metrics-same-run"},
        ])
        self.assertEqual(await self.recall(AGENT_A, DEFAULT_AGENT_TOKEN),
                         [item for item in alpha if item["memory_id"] == private_job])
        for scope, token in (
            (B_OTHER_APP, AGENT_B_TOKEN),
            (B_OTHER_ENV, AGENT_B_TOKEN),
            (OTHER_TENANT, OTHER_TENANT_TOKEN),
        ):
            with self.subTest(scope=scope):
                self.assertEqual(await self.recall(scope, token), [])
        self.assertFalse((self.workspace.parent / "prod").exists())
        self.assertFalse((self.workspace.parent.parent / "fulfillment").exists())

    async def test_app_fact_revision_rejects_stale_approval_and_disables_stable_id(self):
        target = {"target": "app", "fact_key": FACT_KEY}
        first = (await self.capture(
            AGENT_A, AGENT_A_TOKEN, "initial", "pgpool connection timeout at 96.", **target,
        )).raise_for_status().json()
        stale = (await self.capture(
            AGENT_B, AGENT_B_TOKEN, "competing", "pgpool connection timeout at 128.", **target,
        )).raise_for_status().json()
        memory_id = first["memory_id"]
        self.assertEqual(stale["memory_id"], memory_id)
        self.assertNotEqual(first["job_id"], stale["job_id"])
        await wait_for(self.client, headers(AGENT_A_TOKEN), first["job_id"], "PENDING_REVIEW")
        await wait_for(self.client, headers(AGENT_B_TOKEN), stale["job_id"], "PENDING_REVIEW")
        self.assertEqual((await self.approve(first["job_id"])).raise_for_status().json()["version"], 1)
        await wait_for(self.client, headers(AGENT_A_TOKEN), first["job_id"], "ACTIVE")
        self.assertEqual((await self.approve(stale["job_id"])).status_code, 409)

        updated = (await self.capture(
            AGENT_B, AGENT_B_TOKEN, "reviewed-update", "pgpool connection timeout at 256.",
            **target, base_version=1,
        )).raise_for_status().json()
        self.assertEqual(updated["memory_id"], memory_id)
        await wait_for(self.client, headers(AGENT_B_TOKEN), updated["job_id"], "PENDING_REVIEW")
        self.assertEqual([item["version"] for item in await self.recall(AGENT_A, AGENT_A_TOKEN)], [1])
        self.assertEqual((await self.approve(updated["job_id"])).raise_for_status().json()["version"], 2)
        await wait_for(self.client, headers(AGENT_B_TOKEN), updated["job_id"], "ACTIVE")
        retired = await self.client.get(f"/memory/jobs/{first['job_id']}", headers=headers(AGENT_A_TOKEN))
        self.assertEqual(retired.raise_for_status().json()["status"], "SUPERSEDED")
        records = await self.recall(AGENT_A, AGENT_A_TOKEN)
        self.assertEqual([(item["memory_id"], item["version"]) for item in records], [(memory_id, 2)])
        self.assertEqual(records[0]["source_refs"][0]["source_id"], "session-reviewed-update")
        self.assertTrue((self.workspace / "daily" / "sre" / memory_id / "v1.md").is_file())

        disable_url = f"/memory/records/{memory_id}/disable"
        forbidden = await self.client.post(disable_url, headers=headers(DEFAULT_REVIEWER_TOKEN))
        self.assertEqual(forbidden.status_code, 404)
        for _ in range(2):
            result = (await self.client.post(disable_url, headers=headers(APP_REVIEWER_TOKEN))).raise_for_status().json()
            self.assertEqual((result["memory_id"], result["version"], result["status"]), (memory_id, 2, "DISABLED"))
        self.assertEqual(await self.recall(AGENT_B, AGENT_B_TOKEN), [])
