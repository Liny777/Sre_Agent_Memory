"""A bounded collection of published ReMe workspaces for application memory."""

import asyncio
import re
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from .provider import ProviderError, ReMeProvider


_PATH_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


class WorkspaceCapacityError(ProviderError):
    """Every workspace slot is leased or starting."""


@dataclass
class _Workspace:
    provider: ReMeProvider
    started: asyncio.Task[None]
    leases: int = 0


def _observe_start(task: asyncio.Task[None]) -> None:
    if not task.cancelled():
        task.exception()


class AppWorkspaces:
    """Load published workspace SDKs on demand and evict only idle instances."""

    def __init__(self, root: Path, *, max_open: int = 8) -> None:
        if max_open < 1:
            raise ValueError("max_open must be positive")
        if root.is_symlink():
            raise ValueError("The APP workspace root cannot be a symlink")
        self._root = root.parent.resolve() / root.name
        self._max_open = max_open
        self._open: OrderedDict[Path, _Workspace] = OrderedDict()
        self._lock = asyncio.Lock()
        self._idle = asyncio.Event()
        self._idle.set()
        self._closed = False

    def _path(self, tenant_id: str, app_id: str, env: str) -> Path:
        if any(not _PATH_COMPONENT.fullmatch(value) for value in (tenant_id, app_id, env)):
            raise ValueError("APP workspace identifiers must be valid path components")
        path = self._root / tenant_id / "apps" / app_id / env
        if path.resolve() != path:
            raise ValueError("An APP workspace path cannot traverse symlinks")
        return path

    def _check_existing_names(self, path: Path) -> None:
        # A case-insensitive data volume must not alias two asset identities.
        while path != self._root.parent:
            if path.exists() and not any(child.name == path.name for child in path.parent.iterdir()):
                raise ValueError("An APP workspace path must use exact directory names")
            path = path.parent

    async def _load(self, path: Path, *, create: bool) -> _Workspace | None:
        if not create and not path.is_dir():
            return None
        entry = self._open.get(path)
        if entry is not None:
            if entry.leases or not entry.started.done():
                return entry
            if not entry.started.cancelled() and entry.started.exception() is None:
                return entry
            del self._open[path]

        self._check_existing_names(path)
        if len(self._open) >= self._max_open:
            victim = next(
                (key for key, value in self._open.items() if not value.leases and value.started.done()),
                None,
            )
            if victim is None:
                raise WorkspaceCapacityError("All APP workspace slots are in use")
            await self._open.pop(victim).provider.close()

        if path.resolve() != path:
            raise ValueError("An APP workspace path cannot traverse symlinks")
        if create:
            # Reserve the exact name before another workspace can start on the same volume.
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        elif not path.is_dir():
            return None
        provider = ReMeProvider(path)
        if provider.workspace_root != path:
            raise ValueError("An APP workspace path cannot traverse symlinks")
        started = asyncio.create_task(provider.start())
        # An abandoned recall may time out before the shared startup completes.
        started.add_done_callback(_observe_start)
        entry = _Workspace(provider, started)
        self._open[path] = entry
        return entry

    @asynccontextmanager
    async def use(
        self,
        tenant_id: str,
        app_id: str,
        env: str,
        *,
        create: bool = False,
    ) -> AsyncIterator[ReMeProvider | None]:
        """Lease one workspace. The caller resolves permissions before calling."""
        path = self._path(tenant_id, app_id, env)
        async with self._lock:
            if self._closed:
                raise ProviderError("The APP workspace pool is closed")
            entry = await self._load(path, create=create)
            if entry is not None:
                entry.leases += 1
                self._idle.clear()

        if entry is None:
            yield None
            return

        try:
            await asyncio.shield(entry.started)
            yield entry.provider
        finally:
            entry.leases -= 1
            self._open.move_to_end(path)
            if all(value.leases == 0 for value in self._open.values()):
                self._idle.set()

    async def close(self) -> None:
        """Reject new leases, drain active operations and close the SDKs."""
        async with self._lock:
            self._closed = True
        await self._idle.wait()

        errors = []
        async with self._lock:
            while self._open:
                path, entry = next(iter(self._open.items()))
                if not entry.started.cancelled():
                    with suppress(Exception):
                        await asyncio.shield(entry.started)
                del self._open[path]
                try:
                    await entry.provider.close()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise ExceptionGroup("Failed to close APP workspace providers", errors)
