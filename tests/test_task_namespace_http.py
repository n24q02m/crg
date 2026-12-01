"""Background tasks run against the caller's graph, never the shared one.

``graph`` and ``security`` accept MCP background tasks. A task runs on the
tasks worker, outside the HTTP request that submitted it, so the namespace a
multi-user server scopes the graph by has to reach the worker too. These tests
serve the app that ``run_http`` builds on a loopback port and submit tasks with
``fastmcp_tasks.client.call_tool_task``, the way a remote client does. Graph
files are read back with read-only SQLite, not through crg, so no check depends
on the identity lookup under test.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import threading
import time
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastmcp import Client
from fastmcp_tasks.client import call_tool_task
from hull_core.auth.tokens import hash_token
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import CallToolResult, TextContent

from crg import server as crg_server
from crg.tools import build_or_update_graph

# Each test boots a uvicorn server and a task worker and makes several round
# trips; the 30 s default leaves too little room on a slow runner.
pytestmark = pytest.mark.timeout(120)

ALICE_TOKEN = "alice-placeholder-token"
BOB_TOKEN = "bob-placeholder-token"
SHARED_TOKEN = "shared-placeholder-token"

HOST_FN = "host_only_function"
ALICE_FN = "alice_only_function"
BOB_FN = "bob_only_function"


def _git_repo(path: Path, fn: str, *, shell_sink: bool = False) -> Path:
    """A one-file git repo defining ``fn``; ``shell_sink`` adds a scan finding."""
    path.mkdir()
    sink = "    subprocess.run(value, shell=True)\n" if shell_sink else ""
    (path / "core.py").write_text(
        f"import subprocess\n\n\ndef {fn}(value):\n{sink}    return helper(value)\n"
        "\n\ndef helper(value):\n    return value.strip()\n",
        encoding="utf-8",
    )
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "i"],
    ):
        subprocess.run(cmd, cwd=path, capture_output=True, check=True)
    return path


def _node_names(db: Path) -> set[str]:
    if not db.is_file():
        return set()
    uri = f"file:{db.as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return {row[0] for row in conn.execute("SELECT name FROM nodes")}


def _repo_db(repo: Path) -> Path:
    return repo / ".crg" / "graph.db"


def _captured_app(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The ASGI app ``run_http`` would serve, captured instead of bound."""
    apps: list[Any] = []

    class _Capture:
        def __init__(self, config: uvicorn.Config) -> None:
            apps.append(config.app)

        async def serve(self) -> None:
            return None

    with monkeypatch.context() as patch:
        patch.setattr(uvicorn, "Server", _Capture)
        asyncio.run(crg_server.run_http())
    return apps[0]


@contextmanager
def _serve(app: Any) -> Generator[str]:
    """Serve ``app`` with uvicorn (lifespan on) on a free port; yield the URL."""
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="warning", lifespan="on"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


@contextmanager
def _crg_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_toml: str
) -> Generator[str]:
    """Serve crg over HTTP with ``[server]`` settings ``server_toml``."""
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "config.toml").write_text(
        f'[server]\nhost = "127.0.0.1"\n{server_toml}', encoding="utf-8"
    )
    monkeypatch.setenv("CRG_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("CRG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MCP_HOST", "127.0.0.1")
    monkeypatch.delenv("MCP_PORT", raising=False)
    with _serve(_captured_app(monkeypatch)) as url:
        yield url


def _multi_toml(tmp_path: Path) -> str:
    # Both users may read every repo under ``tmp_path``, the host's included,
    # so the checks below test the namespace each task resolves, not the roots.
    users = tmp_path / "users.toml"
    roots = f'allowed_roots = ["{tmp_path.as_posix()}"]\n'
    users.write_text(
        f'[users.alice]\ntoken_hash = "{hash_token(ALICE_TOKEN)}"\n'
        f'namespace = "alice"\n{roots}\n'
        f'[users.bob]\ntoken_hash = "{hash_token(BOB_TOKEN)}"\n'
        f'namespace = "bob"\n{roots}',
        encoding="utf-8",
    )
    return f'auth = "multi"\nusers_file = "{users.as_posix()}"\n'


@pytest.fixture
def host_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo the host indexed with no caller bound (stdio / CLI style).

    Its graph is the shared repo-local one and holds a function no tenant
    indexed, so any tenant that can see it is reading the host's graph.
    """
    monkeypatch.setenv("CRG_DATA_DIR", str(tmp_path / "data"))
    repo = _git_repo(tmp_path / "host-repo", HOST_FN, shell_sink=True)
    built = build_or_update_graph(full_rebuild=True, repo_root=str(repo))
    assert built["status"] == "ok", built
    assert HOST_FN in _node_names(_repo_db(repo))
    return repo


@pytest.fixture
def multi_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_repo: Path
) -> Generator[str]:
    """A running ``auth = "multi"`` server with users alice and bob."""
    with _crg_http(tmp_path, monkeypatch, _multi_toml(tmp_path)) as url:
        yield url


async def _call(
    url: str | None, token: str | None, tool: str, args: dict[str, Any], *, task: bool
) -> tuple[bool, str]:
    """Call ``tool``; return (is_error, text).

    ``task`` submits a background task with ``call_tool_task``. Otherwise the
    call is a plain request over a bare MCP session: a FastMCP client with the
    tasks extension loaded runs task-optional tools as tasks even from
    ``call_tool``, so it cannot serve as the plain control. ``url=None`` calls
    the in-process server, the path stdio takes.
    """
    result: Any
    if task:
        target = crg_server.mcp if url is None else url
        async with Client(target, auth=token, timeout=120) as client:
            handle = await call_tool_task(client, tool, args, raise_on_error=False)
            result = await handle.result()
    else:
        assert url is not None and token is not None
        http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
        async with (
            http,
            streamable_http_client(url, http_client=http) as (read, write, *_),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            result = await session.call_tool(tool, args, read_timeout_seconds=120)
        assert isinstance(result, CallToolResult), result
    text = "\n".join(b.text for b in result.content if isinstance(b, TextContent))
    return bool(result.is_error), text


def _sub_db(tmp_path: Path, namespace: str) -> Path:
    return tmp_path / "data" / "subs" / namespace / "graph.db"


async def test_task_build_lands_in_each_callers_namespace(
    tmp_path: Path, multi_url: str
) -> None:
    alice_repo = _git_repo(tmp_path / "alice-repo", ALICE_FN)
    bob_repo = _git_repo(tmp_path / "bob-repo", BOB_FN)

    alice, bob = await asyncio.gather(
        _call(
            multi_url,
            ALICE_TOKEN,
            "graph",
            {"action": "build", "full_rebuild": True, "repo_root": str(alice_repo)},
            task=True,
        ),
        _call(
            multi_url,
            BOB_TOKEN,
            "graph",
            {"action": "build", "full_rebuild": True, "repo_root": str(bob_repo)},
            task=True,
        ),
    )

    assert alice[0] is False and bob[0] is False, (alice, bob)
    assert not _repo_db(alice_repo).exists()
    assert not _repo_db(bob_repo).exists()
    alice_nodes = _node_names(_sub_db(tmp_path, "alice"))
    bob_nodes = _node_names(_sub_db(tmp_path, "bob"))
    assert ALICE_FN in alice_nodes and BOB_FN not in alice_nodes
    assert BOB_FN in bob_nodes and ALICE_FN not in bob_nodes


async def test_task_stats_and_export_read_only_the_callers_graph(
    tmp_path: Path, multi_url: str, host_repo: Path
) -> None:
    alice_repo = _git_repo(tmp_path / "alice-repo", ALICE_FN)
    is_error, text = await _call(
        multi_url,
        ALICE_TOKEN,
        "graph",
        {"action": "build", "full_rebuild": True, "repo_root": str(alice_repo)},
        task=False,
    )
    assert not is_error, text
    alice_nodes = _node_names(_sub_db(tmp_path, "alice"))
    assert ALICE_FN in alice_nodes

    is_error, stats = await _call(
        multi_url,
        ALICE_TOKEN,
        "graph",
        {"action": "stats", "repo_root": str(alice_repo)},
        task=True,
    )
    assert not is_error, stats
    assert f"Total nodes: {len(alice_nodes)}" in stats
    assert not _repo_db(alice_repo).exists()

    is_error, export = await _call(
        multi_url,
        ALICE_TOKEN,
        "graph",
        {"action": "export", "format": "json-ld", "repo_root": str(host_repo)},
        task=True,
    )
    assert not is_error, export
    assert ALICE_FN in export
    assert HOST_FN not in export


async def test_other_tenant_task_cannot_read_the_host_graph(
    multi_url: str, host_repo: Path
) -> None:
    export_args = {"action": "export", "format": "json-ld", "repo_root": str(host_repo)}
    scan_args = {"action": "scan", "repo_root": str(host_repo)}

    for task in (False, True):
        is_error, export = await _call(
            multi_url, BOB_TOKEN, "graph", export_args, task=task
        )
        assert not is_error, export
        assert HOST_FN not in export, f"task={task}"

        is_error, scan = await _call(
            multi_url, BOB_TOKEN, "security", scan_args, task=task
        )
        assert not is_error, scan
        assert json.loads(scan)["total"] == 0, f"task={task}: {scan}"


async def test_unbound_task_identity_is_a_tool_error(
    tmp_path: Path, multi_url: str, host_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hull_core.auth.context as hull_ctx

    # A worker that cannot restore the submitting caller: hull resolves a
    # task's caller through this hook.
    monkeypatch.setattr(hull_ctx, "_identity_from_access_token", lambda: None)
    bob_repo = _git_repo(tmp_path / "bob-repo", BOB_FN)
    host_before = _node_names(_repo_db(host_repo))

    calls = [
        (
            "graph",
            {"action": "export", "format": "json-ld", "repo_root": str(host_repo)},
        ),
        ("security", {"action": "scan", "repo_root": str(host_repo)}),
        ("security", {"action": "report", "repo_root": str(host_repo)}),
        (
            "security",
            {
                "action": "suppress",
                "rule_id": "shell-true",
                "repo_root": str(host_repo),
            },
        ),
        (
            "graph",
            {"action": "build", "full_rebuild": True, "repo_root": str(bob_repo)},
        ),
    ]
    for tool, args in calls:
        is_error, text = await _call(multi_url, BOB_TOKEN, tool, args, task=True)
        assert is_error, f"{tool} {args['action']} ran without a caller: {text[:300]}"
        assert HOST_FN not in text

    assert not (bob_repo / ".crg").exists()
    assert not (host_repo / ".crg" / "security-suppressions.json").exists()
    assert _node_names(_repo_db(host_repo)) == host_before


@pytest.fixture
def token_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[str]:
    """A running ``auth = "token"`` server: one shared token, no namespaces."""
    server_toml = f'auth = "token"\ntoken_hash = "{hash_token(SHARED_TOKEN)}"\n'
    with _crg_http(tmp_path, monkeypatch, server_toml) as url:
        yield url


async def test_token_mode_task_keeps_the_shared_repo_graph(
    tmp_path: Path, token_url: str
) -> None:
    repo = _git_repo(tmp_path / "shared-repo", ALICE_FN)

    is_error, text = await _call(
        token_url,
        SHARED_TOKEN,
        "graph",
        {"action": "build", "full_rebuild": True, "repo_root": str(repo)},
        task=True,
    )

    assert not is_error, text
    assert ALICE_FN in _node_names(_repo_db(repo))
    assert not (tmp_path / "data" / "subs").exists()


async def test_in_process_task_keeps_the_shared_repo_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CRG_DATA_DIR", str(tmp_path / "data"))
    repo = _git_repo(tmp_path / "local-repo", ALICE_FN)

    is_error, text = await _call(
        None,
        None,
        "graph",
        {"action": "build", "full_rebuild": True, "repo_root": str(repo)},
        task=True,
    )

    assert not is_error, text
    assert ALICE_FN in _node_names(_repo_db(repo))
    assert not (tmp_path / "data" / "subs").exists()
