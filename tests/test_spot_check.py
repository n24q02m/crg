"""Tests for #318: spot_check action returns N random callsite snippets.

After a callers_of / callees_of / inheritors_of / importers_of query,
``spot_check(n=3)`` should return source snippets at 3 random callsites
from that result without re-running the query.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from crg.graph import GraphStore
from crg.parser import EdgeInfo, NodeInfo
from crg.tools import (
    _LAST_CALLERS_RESULT,
    query_graph,
    spot_check_last_callers,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    """Clear the per-repo last-result cache between tests."""
    _LAST_CALLERS_RESULT.clear()
    yield
    _LAST_CALLERS_RESULT.clear()


@pytest.fixture
def repo_with_callers(tmp_path):
    """Repo where 5 callers reference one Function across multiple files."""
    (tmp_path / ".git").mkdir()
    crg = tmp_path / ".crg"
    crg.mkdir()
    (crg / ".gitignore").write_text("*\n")

    # Target function
    target_py = tmp_path / "target.py"
    target_py.write_text("def fn():\n    return 1\n")
    abs_target = str(target_py)

    # 5 callers, each in its own file
    callers: list[str] = []
    for i in range(5):
        p = tmp_path / f"caller_{i}.py"
        p.write_text(f"from target import fn\n\n\ndef use_fn_{i}():\n    return fn()\n")
        callers.append(str(p))

    db = crg / "graph.db"
    store = GraphStore(str(db))
    store.upsert_node(
        NodeInfo(
            kind="File",
            name=abs_target,
            file_path=abs_target,
            line_start=1,
            line_end=2,
            language="python",
        )
    )
    store.upsert_node(
        NodeInfo(
            kind="Function",
            name="fn",
            file_path=abs_target,
            line_start=1,
            line_end=2,
            language="python",
        )
    )
    for i, fp in enumerate(callers):
        store.upsert_node(
            NodeInfo(
                kind="File",
                name=fp,
                file_path=fp,
                line_start=1,
                line_end=5,
                language="python",
            )
        )
        store.upsert_node(
            NodeInfo(
                kind="Function",
                name=f"use_fn_{i}",
                file_path=fp,
                line_start=4,
                line_end=5,
                language="python",
            )
        )
        store.upsert_edge(
            EdgeInfo(
                kind="CALLS",
                source=f"{fp}::use_fn_{i}",
                target=f"{abs_target}::fn",
                file_path=fp,
                line=5,
            )
        )
    store.commit()
    store.close()
    return tmp_path, abs_target


def test_spot_check_returns_samples_after_callers_of(repo_with_callers):
    repo, abs_target = repo_with_callers

    # Run callers_of first to populate the cache.
    result = query_graph(
        pattern="callers_of",
        target=f"{abs_target}::fn",
        repo_root=str(repo),
    )
    assert result["status"] == "ok"

    # Now spot_check should return 3 sampled callsite snippets.
    spot = spot_check_last_callers(n=3, repo_root=str(repo))
    assert spot["status"] == "ok"
    assert spot["pattern"] == "callers_of"
    assert len(spot["samples"]) == 3
    for s in spot["samples"]:
        assert s["file"]
        assert s["line"] > 0
        # snippet should contain the line number prefix from the source.
        assert "fn" in s["snippet"] or "use_fn" in s["snippet"]


def test_spot_check_no_cache_returns_no_cache_status(repo_with_callers):
    repo, _ = repo_with_callers
    spot = spot_check_last_callers(n=3, repo_root=str(repo))
    assert spot["status"] == "no_cache"
    assert spot["samples"] == []


def test_spot_check_n_clamped_to_available_edges(repo_with_callers):
    repo, abs_target = repo_with_callers
    query_graph(
        pattern="callers_of",
        target=f"{abs_target}::fn",
        repo_root=str(repo),
    )
    spot = spot_check_last_callers(n=99, repo_root=str(repo))
    assert spot["status"] == "ok"
    # 5 callers in fixture; n=99 clamps to 5.
    assert len(spot["samples"]) == 5


# ---------------------------------------------------------------------------
# Multi mode: the last result belongs to the caller's namespace graph
# ---------------------------------------------------------------------------


@pytest.fixture
def shared_repo(tmp_path, monkeypatch):
    """One host repo that several multi-mode namespaces all point at."""
    monkeypatch.setenv("CRG_DATA_DIR", str(tmp_path / "data"))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    return repo


def _as_caller(monkeypatch, namespace: str | None, *roots: Path) -> None:
    """Make hull name ``namespace`` as the caller; ``None`` is a local caller.

    A ``multi`` caller may read only below ``roots``, its allowed roots.
    """
    import hull_core.auth.context as hull_ctx

    if namespace is None:
        ctx = hull_ctx.AuthContext.local()
    else:
        ctx = hull_ctx.AuthContext(
            uid=namespace,
            namespace=namespace,
            mode="multi",
            allowed_roots=tuple(str(r) for r in roots),
        )
    monkeypatch.setattr(hull_ctx, "current_user", lambda: ctx)


def _seed_callers(db_path, repo, name: str) -> str:
    """Index two callers of ``name`` in ``repo`` into the graph at ``db_path``."""
    target_py = repo / f"{name}.py"
    target_py.write_text(f"def {name}():\n    return 1\n")
    abs_target = str(target_py)
    store = GraphStore(str(db_path))
    try:
        for kind, node_name in (("File", abs_target), ("Function", name)):
            store.upsert_node(
                NodeInfo(
                    kind=kind,
                    name=node_name,
                    file_path=abs_target,
                    line_start=1,
                    line_end=2,
                    language="python",
                )
            )
        for i in range(2):
            caller_py = repo / f"{name}_caller_{i}.py"
            caller_py.write_text(f"def use_{i}():\n    return {name}()\n")
            fp = str(caller_py)
            store.upsert_node(
                NodeInfo(
                    kind="Function",
                    name=f"use_{i}",
                    file_path=fp,
                    line_start=1,
                    line_end=2,
                    language="python",
                )
            )
            store.upsert_edge(
                EdgeInfo(
                    kind="CALLS",
                    source=f"{fp}::use_{i}",
                    target=f"{abs_target}::{name}",
                    file_path=fp,
                    line=2,
                )
            )
        store.commit()
    finally:
        store.close()
    return f"{abs_target}::{name}"


def test_namespace_spot_check_does_not_return_another_namespaces_result(
    shared_repo, monkeypatch
):
    from crg.credential_state import db_path_for_sub

    root = str(shared_repo)
    target = _seed_callers(db_path_for_sub("alice"), shared_repo, "alice_only")

    _as_caller(monkeypatch, "alice", shared_repo)
    assert query_graph(pattern="callers_of", target=target, repo_root=root)["edges"]
    alice = spot_check_last_callers(n=3, repo_root=root)
    assert (alice["status"], alice["target"]) == ("ok", target)
    assert len(alice["samples"]) == 2

    _as_caller(monkeypatch, "bob", shared_repo)
    bob = spot_check_last_callers(n=3, repo_root=root)
    assert bob["status"] == "no_cache", bob.get("summary")
    assert bob["samples"] == []

    _as_caller(monkeypatch, None)
    host = spot_check_last_callers(n=3, repo_root=root)
    assert host["status"] == "no_cache", host.get("summary")


def test_namespace_spot_check_keeps_each_repo_result_apart(
    shared_repo, tmp_path, monkeypatch
):
    """One namespace graph indexes several repos; each keeps its own result."""
    from crg.credential_state import db_path_for_sub

    other = tmp_path / "other"
    other.mkdir()
    (other / ".git").mkdir()
    target = _seed_callers(db_path_for_sub("alice"), shared_repo, "in_repo")

    _as_caller(monkeypatch, "alice", shared_repo, other)
    query_graph(pattern="callers_of", target=target, repo_root=str(shared_repo))
    spot = spot_check_last_callers(n=3, repo_root=str(other))
    assert spot["status"] == "no_cache", spot.get("summary")
    assert spot_check_last_callers(n=3, repo_root=str(shared_repo))["target"] == target
