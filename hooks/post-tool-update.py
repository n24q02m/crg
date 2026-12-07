#!/usr/bin/env python3
"""Cross-platform PostToolUse hook for crg incremental graph updates.

Degrades silently (exit 0) when no graph exists or crg/uvx is unavailable.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from _graph_state import find_repo_root, graph_db_path


def main() -> int:
    try:
        repo_root = find_repo_root(Path.cwd())
        if repo_root is None or not graph_db_path(repo_root).is_file():
            return 0

        try:
            from crg.incremental import incremental_update_from_hook

            incremental_update_from_hook()
            return 0
        except ImportError:
            pass

        uvx = shutil.which("uvx")
        if uvx is None:
            return 0

        subprocess.run(
            [
                uvx,
                "--python",
                "3.13",
                "--from",
                "n24q02m-crg",
                "python",
                "-c",
                "from crg.incremental import incremental_update_from_hook; incremental_update_from_hook()",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
