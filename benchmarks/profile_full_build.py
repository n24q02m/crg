"""Offline per-phase profiler for crg.incremental.full_build() (#1379).

Runs completely locally ($0, no network) against any target repository checkout
and emits JSON timings so large-repo bottlenecks (e.g. django/django) can be
measured reproducibly before and after optimizations.

Run::

    uv run python benchmarks/profile_full_build.py --repo .
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from crg.graph import GraphStore
from crg.incremental import full_build


def profile_repo(repo_root: Path) -> dict:
    resolved_root = repo_root.resolve()
    # Alembic 005_temporal_columns resolves HEAD from a .git ancestor of db_path.
    with tempfile.TemporaryDirectory(prefix=".crg-profile-", dir=resolved_root) as tmp:
        db_path = Path(tmp) / "graph.db"
        store = GraphStore(db_path)
        try:
            summary = full_build(resolved_root, store)
        finally:
            store.close()
    timings = summary["phase_timings_ms"]
    total = max(timings.get("total", 0.0), 1e-9)
    shares = {
        phase: round((ms / total) * 100.0, 2)
        for phase, ms in timings.items()
        if phase != "total"
    }
    return {
        "repo": str(resolved_root),
        "files_parsed": summary["files_parsed"],
        "total_nodes": summary["total_nodes"],
        "total_edges": summary["total_edges"],
        "error_count": len(summary["errors"]),
        "phase_timings_ms": timings,
        "phase_share_pct": shares,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile crg full_build phases locally."
    )
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = profile_repo(args.repo)
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
