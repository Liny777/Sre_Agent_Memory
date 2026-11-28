import asyncio
import tempfile
import unittest
from pathlib import Path

from reme_local.app_workspaces import AppWorkspaces, WorkspaceCapacityError


class AppWorkspacesTest(unittest.IsolatedAsyncioTestCase):
    async def test_lazy_open_active_capacity_and_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "tenants"
            pool = AppWorkspaces(root, max_open=1)
            self.addAsyncCleanup(pool.close)

            async with pool.use("tenant", "checkout", "prod") as unused:
                self.assertIsNone(unused)
            self.assertFalse(root.exists())

            path = "daily/example/v1.md"
            marker = "prodworkspaceprobe0a31"
            async with pool.use("tenant", "checkout", "prod", create=True) as prod:
                await prod.publish(path, f"Confirmed checkout pool limit.\n\n{marker}",
                                   name="Checkout", description="Synthetic evidence")
                async with pool.use("tenant", "checkout", "prod") as same:
                    self.assertIs(same, prod)
                async with pool.use("tenant", "checkout", "test") as missing:
                    self.assertIsNone(missing)
                with self.assertRaises(WorkspaceCapacityError):
                    async with pool.use("tenant", "checkout", "test", create=True):
                        self.fail("An active provider was evicted")
                self.assertFalse((root / "tenant/apps/checkout/test").exists())

            async with pool.use("tenant", "checkout", "test", create=True) as test:
                self.assertNotEqual(test.workspace_root, prod.workspace_root)
                self.assertFalse(await test.is_indexed(path, probe=marker))

            async with pool.use("tenant", "checkout", "prod") as reopened:
                self.assertIsNot(reopened, prod)
                async with asyncio.timeout(15):
                    while not await reopened.is_indexed(path, probe=marker):
                        await asyncio.sleep(0.2)
                closing = asyncio.create_task(pool.close())
                await asyncio.sleep(0)
                self.assertFalse(closing.done())
            await closing
            self.assertTrue((root / "tenant/apps/checkout/prod" / path).is_file())

    async def test_refuses_symlinks_and_case_aliases(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "tenants"
            pool = AppWorkspaces(root)
            self.addAsyncCleanup(pool.close)
            actual = root / "Tenant/apps/Checkout/prod"
            actual.mkdir(parents=True)
            (root / "link").symlink_to(root / "Tenant", target_is_directory=True)

            with self.assertRaises(ValueError):
                async with pool.use("link", "Checkout", "prod"):
                    self.fail("A workspace was resolved through a symlink")
            with self.assertRaises(ValueError):
                async with pool.use("../Tenant", "Checkout", "prod", create=True):
                    self.fail("A path segment escaped the APP workspace root")
            if (root / "Tenant/apps/checkout/prod").is_dir():
                with self.assertRaises(ValueError):
                    async with pool.use("Tenant", "checkout", "prod"):
                        self.fail("Two case-distinct APP identities shared a workspace")
