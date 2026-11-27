"""Local storage and retrieval adapter for the pinned ReMe SDK."""

import asyncio
import os
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import frontmatter
from reme import Application
from reme.config import resolve_app_config

from .config import secret_from_env


class ProviderError(RuntimeError):
    """The underlying ReMe operation failed."""


class PublicationConflict(ProviderError):
    """An immutable path already contains different content."""


class ExtractionNotConfigured(ProviderError):
    """Extraction needs an explicitly enabled and configured model."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    path: str
    text: str
    score: float
    start_line: int
    end_line: int


@dataclass(frozen=True, slots=True)
class ExtractedCard:
    path: str
    content: str
    source_conversation: str | None = None


def _workspace_file(root: Path, path: str) -> Path:
    relative = PurePosixPath(path)
    if (
        len(relative.parts) < 2
        or relative.parts[0] not in {"daily", "digest"}
        or relative.suffix != ".md"
        or str(relative) != path
        or ".." in relative.parts
        or "\\" in path
        or "\0" in path
    ):
        raise ValueError("ReMe path must be relative Markdown under daily/ or digest/")
    target = root.joinpath(*relative.parts)
    if target.resolve() != target:
        raise ValueError("ReMe path cannot traverse symlinks")
    return target


def _application(workspace: Path, *, extraction: bool) -> Application:
    config = resolve_app_config(log_config=False)
    config.update(
        workspace_dir=str(workspace),
        service={"backend": "cli"},
        log_to_console=False,
        log_to_file=False,
        enable_logo=False,
        plugins=[],
    )
    jobs = config["jobs"]
    if extraction:
        names = {"auto_memory", "daily_list", "daily_write", "edit", "frontmatter_update", "move", "read", "write"}
        # The follow-up tag generation step is outside the staged extraction contract.
        jobs["auto_memory"]["steps"] = [
            step for step in jobs["auto_memory"]["steps"] if step["backend"] == "auto_memory_step"
        ]
    else:
        names = {"index_update_loop", "search", "write"}
        jobs["search"]["steps"][0].update(vector_weight=0.0, expand_links=False)
    config["jobs"] = {name: job for name, job in jobs.items() if name in names}

    component_types = {"file_chunker", "file_graph", "file_store", "keyword_index", "tag_index", "tokenizer"}
    if extraction:
        component_types.update({"agent_wrapper", "as_llm", "file_catalog"})
    components = {name: value for name, value in config["components"].items() if name in component_types}
    if extraction:
        components["agent_wrapper"] = {"default": components["agent_wrapper"]["default"]}
        if os.environ.get("LLM_API_KEY_FILE"):
            components["as_llm"]["default"]["credential"]["api_key"] = secret_from_env("LLM_API_KEY")
    config["components"] = components
    return Application(**config)


class ReMeProvider:
    def __init__(
        self,
        workspace_root: Path,
        *,
        staging_root: Path | None = None,
        extraction_enabled: bool = False,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.staging_root = staging_root.resolve() if staging_root is not None else None
        if self.staging_root is not None and (
            self.workspace_root.is_relative_to(self.staging_root)
            or self.staging_root.is_relative_to(self.workspace_root)
        ):
            raise ValueError("Published and staging workspaces must be separate")
        self.extraction_enabled = extraction_enabled
        self._app: Application | None = None
        self._write_lock = asyncio.Lock()
        self._extraction_lock = asyncio.Lock()

    async def start(self) -> None:
        async with self._write_lock:
            if self._app is None:
                app = _application(self.workspace_root, extraction=False)
                await app.start()
                self._app = app

    async def close(self) -> None:
        async with self._write_lock:
            if self._app is not None:
                app, self._app = self._app, None
                await app.close()

    def _published_app(self) -> Application:
        if self._app is None:
            raise ProviderError("ReMe Provider has not started")
        return self._app

    async def publish(self, path: str, content: str, *, name: str, description: str) -> None:
        """Write the specified version once, with exact retries as no-ops."""
        metadata = {
            key: value.strip()
            for key, value in {"name": name, "description": description}.items()
            if value.strip()
        }
        expected = frontmatter.dumps(frontmatter.Post(content, **metadata)) if metadata else content
        if not expected.endswith("\n"):
            expected += "\n"
        expected_bytes = expected.encode("utf-8")

        async with self._write_lock:
            target = _workspace_file(self.workspace_root, path)
            app = self._published_app()
            if target.exists():
                existing = await asyncio.to_thread(target.read_bytes)
                if existing != expected_bytes:
                    raise PublicationConflict("Published ReMe path already contains a different version")
                return

            response = await app.run_job("write", path=path, content=content, name=name, description=description)
            if not response.success:
                raise ProviderError("ReMe could not write the published version")
            try:
                written = await asyncio.to_thread(target.read_bytes)
            except OSError as exc:
                raise ProviderError("ReMe did not leave a readable published version") from exc
            if written != expected_bytes:
                raise ProviderError("ReMe published bytes did not match the reviewed version")

    async def is_indexed(self, path: str, *, probe: str) -> bool:
        """Confirm that native BM25 can retrieve the version's unique body marker."""
        if not probe or not probe.isascii() or not probe.isalnum():
            raise ValueError("The publication probe must be a single ASCII alphanumeric token")
        target = _workspace_file(self.workspace_root, path)
        try:
            content = await asyncio.to_thread(target.read_text, encoding="utf-8")
        except FileNotFoundError:
            return False
        if probe not in content.splitlines():
            return False
        hits = await self.search(probe, allowed_paths={path}, limit=3)
        return any(probe in hit.text.splitlines() for hit in hits)

    async def search(self, query: str, *, allowed_paths: Collection[str], limit: int) -> list[SearchHit]:
        """Search only paths resolved and authorized by the caller."""
        if not allowed_paths or not query.strip() or limit <= 0:
            return []
        allowed = set(allowed_paths)
        for path in allowed:
            _workspace_file(self.workspace_root, path)
        # ReMe 0.4.2.3 applies the path filter before ranking BM25 results.
        response = await self._published_app().run_job(
            "search", query=query, limit=limit, search_filter={"paths": sorted(allowed)}
        )
        if not response.success:
            raise ProviderError("ReMe could not complete the search")

        return [
            SearchHit(
                path=result["path"],
                text=result["text"],
                score=result["scores"].get("score", 0.0),
                start_line=result["start_line"],
                end_line=result["end_line"],
            )
            for result in response.metadata.get("results", [])
            if result.get("path") in allowed
        ][:limit]

    async def extract(
        self,
        staging_path: Path,
        *,
        session_id: str,
        request_id: str,
        messages: list[dict],
    ) -> list[ExtractedCard]:
        """Run native Auto Memory in a job-local staging workspace."""
        if not self.extraction_enabled or not os.environ.get("LLM_MODEL_NAME"):
            raise ExtractionNotConfigured("Enable extraction and configure LLM_MODEL_NAME")
        workspace = staging_path.resolve()
        if (
            self.staging_root is None
            or staging_path.parent.resolve() != self.staging_root
            or workspace.parent != self.staging_root
            or staging_path.is_symlink()
        ):
            raise ValueError("Staging path must be a direct child of the configured staging root")

        async with self._extraction_lock:
            async with _application(workspace, extraction=True) as app:
                response = await app.run_job(
                    "auto_memory",
                    session_id=session_id,
                    request_id=request_id,
                    messages=messages,
                    include_images=False,
                    memory_hint="保留经证据确认的诊断经验和来源。将推测明确标为假设。",
                )
                if not response.success:
                    raise ProviderError("ReMe Auto Memory could not complete extraction")
                path = response.metadata.get("path")
                if not path:
                    return []
                target = _workspace_file(workspace, path)
                raw = await asyncio.to_thread(target.read_text, encoding="utf-8")
                content = frontmatter.loads(raw).content
                source = response.metadata.get("source_conversation")
                return [ExtractedCard(path, content, source)]
