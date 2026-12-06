"""Shared types for cross-repo resolvers (Phase 2 Task 8).

The :class:`TargetRepo` dataclass was originally duplicated across each
language resolver module. Task 8 consolidates it here so the dispatcher
in :mod:`crg.resolver` and every language module
share the exact same type. Each language module re-exports the symbol
to preserve backwards compatibility for callers importing
``TargetRepo`` directly from a specific resolver.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TargetRepo:
    """Per-target descriptor: ``repo_id`` plus its filesystem root."""

    repo_id: str
    root: Path


def resolve_dir_within(root: Path, *parts: str | Path) -> Path | None:
    """Return resolved directory inside ``root`` iff it stays within ``root`` and is a dir.

    Containment (including symlink resolution) is verified before any directory
    stat so callers never probe or walk directories outside ``root``.
    """
    try:
        root_resolved = root.resolve()
        candidate = root_resolved.joinpath(*parts).resolve()
        candidate.relative_to(root_resolved)
    except (OSError, ValueError, RuntimeError):
        return None
    return candidate if candidate.is_dir() else None


def resolve_existing_file(root: Path, *parts: str | Path) -> Path | None:
    """Return ``root``-relative Path iff ``root.joinpath(*parts)`` resolves inside
    ``root`` and is an existing regular file.

    Containment (including symlink resolution) is verified before ``is_file()``
    so callers never leak 1-bit existence outside ``root``.
    """
    try:
        root_resolved = root.resolve()
        candidate = root_resolved.joinpath(*parts).resolve()
        rel = candidate.relative_to(root_resolved)
    except (OSError, ValueError, RuntimeError):
        return None
    return rel if candidate.is_file() else None
