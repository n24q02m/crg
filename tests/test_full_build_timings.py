"""Fail-first tests for full_build() per-phase timing breakdown (#1379)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from crg.graph import GraphStore
from crg.incremental import full_build

EXPECTED_PHASES = {
    "discovery",
    "stale_purge",
    "parse",
    "resolve_php_calls",
    "resolve_bare_calls",
    "resolve_intra_repo",
    "mine_co_changes",
    "link_http_endpoints",
    "persist",
    "total",
}


def test_full_build_reports_per_phase_timings_ms(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def helper(x: int) -> int:\n    return x + 1\n\n"
        "def main() -> int:\n    return helper(1)\n",
        encoding="utf-8",
    )
    store = GraphStore(tmp_path / "graph.db")
    try:
        summary = full_build(repo, store)
    finally:
        store.close()

    assert summary["files_parsed"] == 1
    assert "phase_timings_ms" in summary
    timings = summary["phase_timings_ms"]
    assert set(timings.keys()) == EXPECTED_PHASES
    for name, value in timings.items():
        assert isinstance(value, float), f"{name} timing must be float"
        assert value >= 0.0, f"{name} timing must be non-negative"
    assert timings["total"] >= max(v for k, v in timings.items() if k != "total")


def _count_repo_root_resolves(repo: Path, db_path: Path) -> tuple[dict, int]:
    store = GraphStore(db_path)
    original_resolve = Path.resolve
    calls = 0

    def counting_resolve(self: Path, strict: bool = False) -> Path:
        nonlocal calls
        if self == repo:
            calls += 1
        return original_resolve(self, strict=strict)

    try:
        with patch.object(Path, "resolve", counting_resolve):
            summary = full_build(repo, store)
    finally:
        store.close()
    return summary, calls


def test_full_build_resolves_repo_root_constant_across_file_counts(
    tmp_path: Path,
) -> None:
    small_repo = tmp_path / "small"
    small_repo.mkdir()
    for i in range(2):
        (small_repo / f"mod_{i}.py").write_text(
            f"def fn_{i}() -> int:\n    return {i}\n",
            encoding="utf-8",
        )
    small_summary, small_calls = _count_repo_root_resolves(
        small_repo, tmp_path / "small.db"
    )

    large_repo = tmp_path / "large"
    large_repo.mkdir()
    for i in range(12):
        (large_repo / f"mod_{i}.py").write_text(
            f"def fn_{i}() -> int:\n    return {i}\n",
            encoding="utf-8",
        )
    large_summary, large_calls = _count_repo_root_resolves(
        large_repo, tmp_path / "large.db"
    )

    assert small_summary["files_parsed"] == 2
    assert large_summary["files_parsed"] == 12
    assert small_calls == large_calls
    assert large_calls <= 4
