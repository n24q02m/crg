"""A ``multi`` mode caller only reaches paths under its ``allowed_roots``.

hull's ``users.toml`` gives each user ``allowed_roots``, the filesystem roots
tools may touch (an empty list grants nothing). These tests bind a hull
identity the way the auth middleware does and check that every way a tool
picks a repo root (explicit argument, server default, cwd fallback, extra
federated roots) and every file a tool reads from a graph path stays inside
those roots. stdio/local, ``no-auth`` and ``token`` callers keep working on
any repo.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

import crg.tools as tools
from crg.graph import GraphStore
from crg.parser import EdgeInfo, NodeInfo
from crg.security import Tag
from crg.security.semgrep_engine import SemgrepResult

_MARKER = "OUTSIDE_ROOT_MARKER"


@pytest.fixture
def layout(tmp_path: Path, monkeypatch) -> Iterator[dict[str, Path]]:
    """An allowed root holding one repo, plus a repo outside it."""
    monkeypatch.setenv("CRG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(tools, "_default_repo_root", None)
    tools._LAST_CALLERS_RESULT.clear()

    allowed = tmp_path / "allowed"
    repo = allowed / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "a.py").write_text("def fn():\n    return 1\n", encoding="utf-8")

    outside = tmp_path / "outside" / "repo"
    (outside / ".git").mkdir(parents=True)
    (outside / "secret.py").write_text(
        f"import asyncio\n{_MARKER} = asyncio.to_thread(fn)\n", encoding="utf-8"
    )
    (outside / "docs").mkdir()
    (outside / "docs" / "LLM-OPTIMIZED-REFERENCE.md").write_text(
        f'<section name="usage">{_MARKER}</section>\n', encoding="utf-8"
    )
    yield {"allowed": allowed, "repo": repo, "outside": outside}
    tools._LAST_CALLERS_RESULT.clear()


def _bind(monkeypatch, mode: str, allowed_roots: tuple[Path, ...] = ()) -> None:
    """Bind the hull request identity; ``mode="local"`` is a stdio caller."""
    import hull_core.auth.context as hull_ctx

    if mode == "local":
        ctx = hull_ctx.AuthContext.local()
    else:
        ctx = hull_ctx.AuthContext(
            uid="alice",
            namespace="alice" if mode == "multi" else "default",
            mode=mode,
            allowed_roots=tuple(str(r) for r in allowed_roots),
        )
    monkeypatch.setattr(hull_ctx, "current_user", lambda: ctx)


def _namespace_files() -> set[str]:
    from crg.credential_state import db_path_for_sub

    store = GraphStore(db_path_for_sub("alice"))
    try:
        return {fp for (fp,) in store._conn.execute("SELECT file_path FROM nodes")}
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Repo root resolution
# ---------------------------------------------------------------------------


def test_repo_root_inside_allowed_roots_is_served(layout, monkeypatch) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    result = tools.build_or_update_graph(
        full_rebuild=True, repo_root=str(layout["repo"])
    )
    assert result["status"] == "ok"
    assert result["files_parsed"] == 1


def test_explicit_repo_root_outside_allowed_roots_is_refused(
    layout, monkeypatch
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tools.build_or_update_graph(full_rebuild=True, repo_root=str(layout["outside"]))
    assert not any(_MARKER in fp or "outside" in fp for fp in _namespace_files())


def test_server_default_root_outside_allowed_roots_is_refused(
    layout, monkeypatch
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    monkeypatch.setattr(tools, "_default_repo_root", str(layout["outside"]))
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tools.build_or_update_graph(full_rebuild=True)


def test_cwd_fallback_outside_allowed_roots_is_refused(layout, monkeypatch) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    monkeypatch.chdir(layout["outside"])
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tools.build_or_update_graph(full_rebuild=True)


def test_symlink_inside_allowed_root_cannot_escape_it(layout, monkeypatch) -> None:
    link = layout["allowed"] / "link"
    link.symlink_to(layout["outside"], target_is_directory=True)
    _bind(monkeypatch, "multi", (layout["allowed"],))
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tools.build_or_update_graph(full_rebuild=True, repo_root=str(link))


def test_empty_allowed_roots_grants_nothing(layout, monkeypatch) -> None:
    _bind(monkeypatch, "multi", ())
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tools.build_or_update_graph(full_rebuild=True, repo_root=str(layout["repo"]))


def test_refusal_does_not_reveal_whether_an_outside_path_exists(
    layout, monkeypatch
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    missing = layout["outside"].parent / "no-such-dir"
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tools.build_or_update_graph(full_rebuild=True, repo_root=str(missing))


def test_extra_federated_root_outside_allowed_roots_is_refused(
    layout, monkeypatch
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tools.build_or_update_graph(
            full_rebuild=True,
            repo_root=str(layout["repo"]),
            roots=[str(layout["outside"])],
        )
    assert not any("secret.py" in fp for fp in _namespace_files())


@pytest.mark.parametrize("mode", ["local", "no-auth", "token"])
def test_callers_without_per_user_roots_are_not_restricted(
    layout, monkeypatch, mode: str
) -> None:
    _bind(monkeypatch, mode, ())
    result = tools.build_or_update_graph(
        full_rebuild=True, repo_root=str(layout["outside"])
    )
    assert result["status"] == "ok"
    assert result["files_parsed"] == 1
    assert (layout["outside"] / ".crg" / "graph.db").is_file()


# ---------------------------------------------------------------------------
# Every tool that takes repo_root goes through the same check
# ---------------------------------------------------------------------------


def _server_config(action: str):
    import asyncio

    from crg.server import config

    return lambda root: asyncio.run(config(action=action, repo_root=root))


_TOOLS = {
    "list_graph_stats": lambda root: tools.list_graph_stats(repo_root=root),
    "embed_graph": lambda root: tools.embed_graph(repo_root=root),
    "semantic_search_nodes": lambda root: tools.semantic_search_nodes(
        query="fn", repo_root=root
    ),
    "query_graph": lambda root: tools.query_graph(
        pattern="file_summary", target="a.py", repo_root=root
    ),
    "get_impact_radius": lambda root: tools.get_impact_radius(
        changed_files=["secret.py"], repo_root=root
    ),
    "get_review_context": lambda root: tools.get_review_context(
        changed_files=["secret.py"], repo_root=root, include_ownership=False
    ),
    "spot_check_last_callers": lambda root: tools.spot_check_last_callers(
        repo_root=root
    ),
    "get_docs_section": lambda root: tools.get_docs_section(
        section_name="usage", repo_root=root
    ),
    "security_scan": lambda root: tools.security_scan(repo_root=root),
    "security_report": lambda root: tools.security_report(repo_root=root),
    "security_suppress": lambda root: tools.security_suppress(
        rule_id="x", repo_root=root
    ),
    "config_status": _server_config("status"),
    "config_cache_clear": _server_config("cache_clear"),
}


@pytest.mark.parametrize("name", sorted(_TOOLS))
def test_every_repo_root_tool_refuses_a_root_outside_allowed_roots(
    layout, monkeypatch, name: str
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))

    def _no_backend(*args, **kwargs):
        raise AssertionError("tool went past the root check")

    monkeypatch.setattr(tools, "init_backend", _no_backend)
    with pytest.raises(PermissionError, match="outside allowed roots"):
        _TOOLS[name](str(layout["outside"]))


# ---------------------------------------------------------------------------
# Files read from paths stored in the caller's graph
# ---------------------------------------------------------------------------


def _seed_namespace_graph(nodes: list[NodeInfo], edges: list[EdgeInfo]) -> None:
    from crg.credential_state import db_path_for_sub

    store = GraphStore(db_path_for_sub("alice"))
    try:
        for node in nodes:
            store.upsert_node(node)
        for edge in edges:
            store.upsert_edge(edge)
        store.commit()
    finally:
        store.close()


def _fn_nodes(repo: Path, outside: Path) -> tuple[str, str, list[NodeInfo]]:
    abs_a = str(repo / "a.py")
    abs_secret = str(outside / "secret.py")
    nodes = [
        NodeInfo(
            kind="File",
            name=abs_a,
            file_path=abs_a,
            line_start=1,
            line_end=2,
            language="python",
        ),
        NodeInfo(
            kind="Function",
            name="fn",
            file_path=abs_a,
            line_start=1,
            line_end=2,
            language="python",
        ),
        NodeInfo(
            kind="File",
            name=abs_secret,
            file_path=abs_secret,
            line_start=1,
            line_end=2,
            language="python",
        ),
        NodeInfo(
            kind="Function",
            name="use_fn",
            file_path=abs_secret,
            line_start=2,
            line_end=2,
            language="python",
        ),
    ]
    return abs_a, abs_secret, nodes


def test_spot_check_does_not_read_a_graph_path_outside_allowed_roots(
    layout, monkeypatch
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    abs_a, abs_secret, nodes = _fn_nodes(layout["repo"], layout["outside"])
    _seed_namespace_graph(
        nodes,
        [
            EdgeInfo(
                kind="CALLS",
                source=f"{abs_secret}::use_fn",
                target=f"{abs_a}::fn",
                file_path=abs_secret,
                line=2,
            )
        ],
    )
    root = str(layout["repo"])
    assert (
        tools.query_graph(pattern="callers_of", target=f"{abs_a}::fn", repo_root=root)[
            "status"
        ]
        == "ok"
    )

    spot = tools.spot_check_last_callers(n=1, repo_root=root)
    assert spot["status"] == "ok"
    assert len(spot["samples"]) == 1
    assert _MARKER not in spot["samples"][0]["snippet"]


def test_dynamic_dispatch_hints_skip_a_graph_path_outside_allowed_roots(
    layout, monkeypatch
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    abs_a, abs_secret, nodes = _fn_nodes(layout["repo"], layout["outside"])
    _seed_namespace_graph(
        nodes,
        [
            EdgeInfo(
                kind="IMPORTS_FROM",
                source=abs_secret,
                target=abs_a,
                file_path=abs_secret,
                line=1,
            )
        ],
    )
    result = tools.query_graph(
        pattern="callers_of", target=f"{abs_a}::fn", repo_root=str(layout["repo"])
    )
    assert result["status"] == "ok"
    hints = result.get("dynamic_dispatch_hints", {}).get("same_file_references", [])
    assert not [h for h in hints if _MARKER in str(h)]


def test_semgrep_impact_scan_skips_a_graph_path_outside_allowed_roots(
    layout, monkeypatch
) -> None:
    _bind(monkeypatch, "multi", (layout["allowed"],))
    abs_a, abs_secret, nodes = _fn_nodes(layout["repo"], layout["outside"])
    _seed_namespace_graph(
        nodes,
        [
            EdgeInfo(
                kind="CALLS",
                source=f"{abs_secret}::use_fn",
                target=f"{abs_a}::fn",
                file_path=abs_secret,
                line=2,
            )
        ],
    )
    monkeypatch.setattr(tools, "get_changed_files", lambda root, base: ["a.py"])
    scanned: list[Path] = []

    class _RecordingScanner:
        def __init__(self, *args, **kwargs):
            return None

        def scan_path(self, target):
            scanned.append(Path(target))
            return SemgrepResult(
                tags=[Tag(rule_id="r", severity="LOW", message="m", line=1)],
                raw_output="{}",
            )

    with patch("crg.tools.SemgrepScanner", new=_RecordingScanner):
        payload = tools.security_scan(
            repo_root=str(layout["repo"]), engine="semgrep", scope="impact"
        )
    assert payload["scope"] == "impact"
    assert Path(abs_a) in scanned
    assert Path(abs_secret) not in scanned


# ---------------------------------------------------------------------------
# The review's ownership report stays under the repo root
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Dev",
            "GIT_AUTHOR_EMAIL": "dev@example.invalid",
            "GIT_COMMITTER_NAME": "Dev",
            "GIT_COMMITTER_EMAIL": "dev@example.invalid",
        },
    )


def _commit(repo: Path, lines: dict[str, str], msg: str) -> None:
    for rel, line in lines.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"{line}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)


@pytest.fixture
def subdir_root(tmp_path: Path, monkeypatch) -> Path:
    """The ``pkg`` subdirectory of a git repo, used as the repo root.

    ``pkg/inside.py`` changes in all four commits, together with
    ``pkg/util.py`` twice and with ``other/hot.py`` (outside the root) three
    times. ``README.md`` sits at the top level, outside the root.
    """
    monkeypatch.setenv("CRG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(tools, "_default_repo_root", None)
    top = tmp_path / "mono"
    top.mkdir()
    _git(top, "init", "-q")
    _commit(
        top,
        {
            "pkg/inside.py": "a = 1",
            "pkg/util.py": "u = 1",
            "other/hot.py": "h = 1",
            "README.md": _MARKER,
        },
        "feat: start",
    )
    _commit(
        top,
        {"pkg/inside.py": "b = 2", "pkg/util.py": "v = 2", "other/hot.py": "i = 2"},
        "feat: two",
    )
    _commit(top, {"pkg/inside.py": "c = 3", "other/hot.py": "j = 3"}, "feat: three")
    _commit(top, {"pkg/inside.py": "d = 4"}, "feat: four")
    root = top / "pkg"
    (root / ".crg").mkdir()
    return root


def _ownership(root: Path, changed_files: list[str]) -> dict:
    result = tools.get_review_context(
        changed_files=changed_files, repo_root=str(root), include_source=False
    )
    ownership = result["context"]["ownership"]
    assert ownership["available"] is True
    return ownership


@pytest.mark.parametrize("mode", ["multi", "local"])
def test_review_ownership_stays_under_a_subdirectory_root(
    subdir_root, monkeypatch, mode: str
) -> None:
    _bind(monkeypatch, mode, (subdir_root,))
    ownership = _ownership(
        subdir_root,
        [
            "inside.py",
            ".",
            "../README.md",
            "../other/hot.py",
            str(subdir_root.parent / "README.md"),
        ],
    )
    # other/hot.py has more commits than pkg/util.py and changes with
    # pkg/inside.py more often, but it is outside the root.
    assert {
        "files": [f["path"] for f in ownership["files"]],
        "modules": [m["path"] for m in ownership["modules"]],
        "hotspots": [h["path"] for h in ownership["hotspots"]],
        "coupling": [(c["source"], c["target"]) for c in ownership["coupling"]],
    } == {
        "files": ["pkg/inside.py"],
        "modules": ["pkg"],
        "hotspots": ["pkg/inside.py", "pkg/util.py"],
        "coupling": [("pkg/inside.py", "pkg/util.py")],
    }
    report = json.dumps(ownership)
    assert "README" not in report
    assert "other/" not in report


def test_review_ownership_does_not_follow_a_changed_symlink_out_of_the_root(
    subdir_root, monkeypatch
) -> None:
    (subdir_root / "link.py").symlink_to(Path("..") / "README.md")
    _bind(monkeypatch, "multi", (subdir_root,))
    ownership = _ownership(subdir_root, ["inside.py", "link.py"])
    assert [f["path"] for f in ownership["files"]] == ["pkg/inside.py"]
    assert "README" not in json.dumps(ownership)


def test_review_ownership_skips_a_committed_symlink_in_a_module(
    subdir_root, monkeypatch
) -> None:
    top = subdir_root.parent
    # Blaming the link would stat and read the outside file it points at.
    (top / "blob.bin").write_bytes(b"\0" * 8)
    (subdir_root / "blob.bin").symlink_to(Path("..") / "blob.bin")
    _git(top, "add", "-A")
    _git(top, "commit", "-q", "-m", "feat: link")
    _bind(monkeypatch, "multi", (subdir_root,))
    ownership = _ownership(subdir_root, ["inside.py"])
    (module,) = ownership["modules"]
    assert module["path"] == "pkg"
    assert (module["files_total"], module["files_analyzed"]) == (2, 2)
    assert "blob.bin" not in json.dumps(ownership)


def test_review_ownership_scopes_change_authors_and_activity_to_root(
    subdir_root, tmp_path: Path, monkeypatch
) -> None:
    global_cfg = tmp_path / "global.gitconfig"
    global_cfg.write_text("[user]\n\temail = host-only@example.invalid\n", "utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_cfg))

    top = subdir_root.parent
    _git(top, "config", "user.email", "parent-cfg@example.invalid")
    outside_file = top / "other" / "hot.py"
    with outside_file.open("a", encoding="utf-8") as fh:
        fh.write("k = 4\n")
    subprocess.run(
        ["git", "-C", str(top), "add", "-A"],
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(top), "commit", "-q", "-m", "feat: outside commit"],
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Outsider",
            "GIT_AUTHOR_EMAIL": "outsider@example.invalid",
            "GIT_COMMITTER_NAME": "Outsider",
            "GIT_COMMITTER_EMAIL": "outsider@example.invalid",
        },
    )
    _bind(monkeypatch, "multi", (subdir_root,))
    ownership = _ownership(subdir_root, ["inside.py"])
    assert ownership["change_authors"] == []
    report = json.dumps(ownership)
    assert "outsider@example.invalid" not in report
    assert "parent-cfg@example.invalid" not in report
    assert "host-only@example.invalid" not in report
