"""Regression tests for W13 CRG residuals."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from crg import credential_state, git_mining, server, tools
from crg.graph import GraphStore
from crg.parser import EdgeInfo, NodeInfo
from crg.resolver._types import TargetRepo, resolve_dir_within, resolve_existing_file
from crg.resolver.go import GoResolver
from crg.resolver.java import JavaResolver
from crg.resolver.rust import RustResolver
from crg.resolver.typescript import TypeScriptResolver
from crg.scip import import_scip_index


def _init_min_repo(repo: Path) -> None:
    (repo / ".git").mkdir(parents=True, exist_ok=True)
    (repo / ".crg").mkdir(parents=True, exist_ok=True)
    store = GraphStore(repo / ".crg" / "graph.db")
    store.upsert_node(
        NodeInfo(
            kind="File",
            name="app.py",
            file_path=str(repo / "app.py"),
            line_start=1,
            line_end=10,
            language="python",
        )
    )
    store.close()


def _try_symlink(link_path: Path, target_path: Path) -> bool:
    try:
        os.symlink(target_path, link_path)
        return True
    except (OSError, NotImplementedError):
        return False


def test_f2_resolve_helpers_reject_traversal_and_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    secret = outside / "secret.ts"
    secret.write_text("export const x = 1;\n", encoding="utf-8")
    (root / "inside.ts").write_text("export const y = 2;\n", encoding="utf-8")
    (root / "pkg").mkdir()

    assert resolve_dir_within(root, "..", "outside") is None
    assert resolve_dir_within(root, "pkg") == (root / "pkg").resolve()
    assert resolve_existing_file(root, "..", "outside", "secret.ts") is None
    assert resolve_existing_file(root, "inside.ts") == Path("inside.ts")

    if _try_symlink(root / "link_out", outside):
        assert resolve_dir_within(root, "link_out") is None
    if _try_symlink(root / "link_secret.ts", secret):
        assert resolve_existing_file(root, "link_secret.ts") is None


def test_f2_resolvers_ignore_paths_escaping_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.ts").write_text("export function leak() {}\n", encoding="utf-8")
    (outside / "Cargo.toml").write_text(
        '[package]\nname = "secret_crate"\n', encoding="utf-8"
    )
    (outside / "src").mkdir()
    (outside / "src" / "lib.rs").write_text("pub fn leak() {}\n", encoding="utf-8")
    (outside / "pkg").mkdir()
    (outside / "pkg" / "mod.go").write_text("package pkg\n", encoding="utf-8")
    (outside / "src" / "main" / "java" / "com" / "ext").mkdir(parents=True)
    (outside / "src" / "main" / "java" / "com" / "ext" / "Leak.java").write_text(
        "class Leak {}\n", encoding="utf-8"
    )

    ts_src = tmp_path / "ts_src"
    ts_tgt = tmp_path / "ts_tgt"
    ts_src.mkdir()
    ts_tgt.mkdir()
    (ts_src / "tsconfig.json").write_text(
        json.dumps({"compilerOptions": {"paths": {"@ext/*": ["../outside/*"]}}}),
        encoding="utf-8",
    )
    (ts_tgt / "package.json").write_text(
        json.dumps({"workspaces": ["../outside"]}), encoding="utf-8"
    )
    ts_res = TypeScriptResolver(ts_src, "ts_src")
    assert (
        ts_res.resolve(
            "import { leak } from '@ext/secret';", [TargetRepo("ts_tgt", ts_tgt)]
        )
        is None
    )

    rust_ws = tmp_path / "rust_ws"
    rust_ws.mkdir()
    (rust_ws / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["../outside"]\n', encoding="utf-8"
    )
    rust_res = RustResolver(rust_ws, "ws")
    assert (
        rust_res.resolve("use secret_crate::leak;", [TargetRepo("ws_t", rust_ws)])
        is None
    )

    java_ws = tmp_path / "java_ws"
    java_ws.mkdir()
    (java_ws / "pom.xml").write_text(
        "<project><modules><module>../outside</module></modules></project>",
        encoding="utf-8",
    )
    java_res = JavaResolver(java_ws, "java_ws")
    assert (
        java_res.resolve("import com.ext.Leak;", [TargetRepo("j_t", java_ws)]) is None
    )

    go_src = tmp_path / "go_src"
    go_tgt = tmp_path / "go_tgt"
    go_src.mkdir()
    go_tgt.mkdir()
    (go_src / "go.mod").write_text(
        "module example.com/src\nreplace example.com/ext => ../outside\n",
        encoding="utf-8",
    )
    go_res = GoResolver(go_src, "go_src")
    assert (
        go_res.resolve(
            'import "example.com/ext/pkg"', "Do", [TargetRepo("go_tgt", go_tgt)]
        )
        is None
    )


def test_f3_scrubbed_permission_error_multi_config_and_help(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "secret_repo_name"
    _init_min_repo(repo)
    uid = "alice-uid-999"
    ctx = SimpleNamespace(
        mode="multi",
        uid=uid,
        sub=uid,
        namespace="ns-alice",
        allowed_roots=[],
    )
    monkeypatch.setattr("hull_core.auth.context.current_user", lambda: ctx)

    with pytest.raises(PermissionError) as exc_info:
        credential_state.ensure_caller_may_access(repo)
    msg = str(exc_info.value)
    assert msg == "path is outside allowed roots"
    assert "secret_repo_name" not in msg
    assert uid not in msg

    allowed_ctx = SimpleNamespace(
        mode="multi",
        uid=uid,
        sub=uid,
        namespace="ns-alice",
        allowed_roots=[str(repo)],
    )
    monkeypatch.setattr("hull_core.auth.context.current_user", lambda: allowed_ctx)
    status = server._config_status(str(repo))
    assert status["status"] == "ok"
    assert status["graph_path"] is None

    def _deny(*args, **kwargs):
        raise PermissionError("path is outside allowed roots")

    monkeypatch.setattr(server, "get_docs_section", _deny)
    # Force fallback branch by targeting a non-existent bundled file name if needed.
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **kw: (_ for _ in ()).throw(FileNotFoundError()),
    )
    help_raw = server.help("graph")
    help_data = json.loads(help_raw)
    assert "Documentation not found" in help_data["error"]


def test_scip_import_rejects_escaping_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_min_repo(repo)
    scip_escape = repo / "escape.scip.json"
    scip_escape.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "relative_path": "../outside.py",
                        "language": "python",
                        "occurrences": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    store = GraphStore(repo / ".crg" / "graph.db")
    try:
        with pytest.raises(ValueError, match="escapes repository root"):
            import_scip_index(store, scip_escape, repo_root=repo)

        abs_scip = repo / "abs.scip.json"
        for abs_path in (
            str((tmp_path / "elsewhere.py").resolve()),
            "/tmp/outside.py",
            "C:/outside.py",
        ):
            abs_scip.write_text(
                json.dumps(
                    {
                        "documents": [
                            {
                                "relative_path": abs_path,
                                "language": "python",
                                "occurrences": [],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="escapes repository root"):
                import_scip_index(store, abs_scip, repo_root=repo)
    finally:
        store.close()


def test_last_callers_result_bounded_lru(tmp_path: Path) -> None:
    tools._LAST_CALLERS_RESULT.clear()
    try:
        total = tools._MAX_LAST_CALLERS_ENTRIES + 8
        for idx in range(total):
            tools._cache_last_callers_result(
                tmp_path / f"db_{idx}.sqlite",
                tmp_path / f"repo_{idx}",
                {"idx": idx},
            )
        assert len(tools._LAST_CALLERS_RESULT) == tools._MAX_LAST_CALLERS_ENTRIES
        keys = list(tools._LAST_CALLERS_RESULT.values())
        assert keys[0]["idx"] == 8
        assert keys[-1]["idx"] == total - 1
    finally:
        tools._LAST_CALLERS_RESULT.clear()


def test_analyze_ownership_timeout_marks_history_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "owned"
    repo.mkdir()
    import subprocess

    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Alice"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "alice@example.com"],
        check=True,
    )
    (repo / "mod.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "mod.py"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )

    real_git_out = git_mining._git_out

    def _timeout_history(top: Path, args: list[str], timeout: float) -> str | None:
        if args and args[0] == "log" and "--numstat" in args:
            return None
        return real_git_out(top, args, timeout)

    monkeypatch.setattr(git_mining, "_git_out", _timeout_history)
    result = git_mining.analyze_ownership(repo, ["mod.py"], exclude_authors=[])
    assert result["history"]["history_unavailable"] is True
    assert result["history"]["commits_scanned"] == 0
    assert result["files"][0]["churn"] is None


def test_relative_paths_and_store_close_for_export_import_scip_and_docs(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_min_repo(repo)
    (repo / "out").mkdir()
    (repo / "mod.py").write_text("def hello():\n    return 1\n", encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        res_exp = tools.export_graph_dispatch(
            repo_root=str(repo), format="crg", output_path="out/export.json"
        )
        assert res_exp["status"] == "ok"
        assert (repo / "out" / "export.json").is_file()

        res_esc = tools.export_graph_dispatch(
            repo_root=str(repo), format="crg", output_path="../escape.json"
        )
        assert res_esc["status"] == "error"

        res_imp = tools.import_graph_dispatch(
            import_path="out/export.json", repo_root=str(repo)
        )
        assert res_imp["status"] == "ok"
        assert (
            tools.import_graph_dispatch(
                import_path="../escape.json", repo_root=str(repo)
            )["status"]
            == "error"
        )

        scip_file = repo / "out" / "index.scip.json"
        scip_file.write_text(
            json.dumps(
                {
                    "documents": [
                        {
                            "relative_path": "mod.py",
                            "language": "python",
                            "occurrences": [],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        res_scip = tools.import_scip_dispatch(
            import_path="out/index.scip.json", repo_root=str(repo)
        )
        assert res_scip["status"] == "ok"
        assert (
            tools.import_scip_dispatch(
                import_path="../escape.scip.json", repo_root=str(repo)
            )["status"]
            == "error"
        )

        docs_res = tools.get_docs_section(section_name="commands", repo_root=str(repo))
        assert isinstance(docs_res, dict)


def test_bare_name_exact_disambiguation_over_substring_collisions(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_min_repo(repo)
    src_file = repo / "app.py"
    src_file.write_text("def foo():\n    return 1\n", encoding="utf-8")
    store = GraphStore(repo / ".crg" / "graph.db")
    try:
        store.upsert_node(
            NodeInfo(
                kind="Function",
                name="foo",
                file_path=str(src_file),
                line_start=1,
                line_end=2,
                language="python",
            )
        )
        store.upsert_node(
            NodeInfo(
                kind="Function",
                name="test_case_9_foo",
                file_path=str(src_file),
                line_start=5,
                line_end=7,
                language="python",
            )
        )
        store.upsert_node(
            NodeInfo(
                kind="Function",
                name="caller_fn",
                file_path=str(src_file),
                line_start=10,
                line_end=12,
                language="python",
            )
        )
        store.upsert_edge(
            EdgeInfo(
                kind="CALLS",
                source=f"{src_file}::caller_fn",
                target=f"{src_file}::foo",
                file_path=str(src_file),
                line=11,
            )
        )
        store.commit()
    finally:
        store.close()

    res = tools.query_graph(pattern="callers_of", target="foo", repo_root=str(repo))
    assert res["status"] == "ok"
    assert any(r.get("name") == "caller_fn" for r in res["results"])
