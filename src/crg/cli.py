"""Console-script entry: local argparse dispatch (de-hosted, no shared core).

Bare invocation and any leading-dash argv (e.g. --http) start the server;
``-h/--help`` and ``-V/--version`` answer for the CLI itself; a leading
positional argv[0] routes to a subcommand (``graph``, ``query``, ``review``,
``security``, ``server``, ``token``, ``config``, ``db``) instead of the server.
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from typing import Any, NoReturn


def _version() -> str:
    """Resolve the installed package version, falling back to 'dev'."""
    for name in ("n24q02m-crg", "better-code-review-graph"):
        try:
            return pkg_version(name)
        except PackageNotFoundError:
            pass
    return "dev"


def _serve(argv: list[str]) -> int | None:
    import argparse

    from .server import serve_main

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--repo-root", default=None)
    parsed, _ = parser.parse_known_args(argv)

    env_overrides: dict[str, str] = {}
    if parsed.http:
        env_overrides["MCP_TRANSPORT"] = "http"
    if parsed.host is not None:
        env_overrides["MCP_HOST"] = parsed.host
    if parsed.port is not None:
        env_overrides["MCP_PORT"] = str(parsed.port)

    prev = {k: os.environ.get(k) for k in env_overrides}
    os.environ.update(env_overrides)
    try:
        if parsed.repo_root is not None:
            serve_main(repo_root=parsed.repo_root)
        else:
            serve_main()
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    return 0


def _print_result(result: dict[str, Any]) -> int:
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if "error" in result else 0


# ---------------------------------------------------------------------------
# 1. graph subcommand
# ---------------------------------------------------------------------------


def _configure_graph(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "graph_action",
        choices=[
            "build",
            "embed",
            "stats",
            "export",
            "import",
            "import-scip",
            "summarize",
            "watch",
        ],
        help="Graph action to run",
    )
    p.add_argument(
        "scip_path",
        nargs="?",
        default=None,
        help="Path to SCIP index file (import-scip only)",
    )
    p.add_argument(
        "--idle-timeout",
        type=float,
        default=1800.0,
        help="Seconds of inactivity before stopping watch (watch only)",
    )
    p.add_argument(
        "--full-rebuild",
        action="store_true",
        default=False,
        help="Re-parse every file (build only)",
    )
    p.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path (auto-detected if omitted)",
    )
    p.add_argument(
        "--base",
        default="HEAD~1",
        help="Git ref for incremental diff (build only)",
    )
    p.add_argument(
        "--roots",
        nargs="*",
        default=None,
        help="Additional repository root paths for federated build",
    )
    p.add_argument(
        "--format",
        choices=["graphml", "json-ld", "dot", "cypher", "crg"],
        default="graphml",
        help="Export format (export only)",
    )
    p.add_argument(
        "--output-path",
        default=None,
        help="Output file path for export",
    )
    p.add_argument(
        "--input-path",
        default="",
        help="Input file path for import",
    )
    p.add_argument(
        "--max-nodes",
        type=int,
        default=500,
        help="Maximum functions to summarize (summarize only)",
    )


def _handle_graph(args: argparse.Namespace) -> int:
    from .tools import (
        _get_store,
        build_or_update_graph,
        embed_graph,
        export_graph_dispatch,
        import_graph_dispatch,
        import_scip_dispatch,
        list_graph_stats,
        summarize_graph_dispatch,
    )

    action = args.graph_action
    if action == "build":
        kwargs: dict[str, Any] = {
            "full_rebuild": args.full_rebuild,
            "repo_root": args.repo_root,
            "base": args.base,
        }
        if args.roots is not None:
            kwargs["roots"] = args.roots
        result = build_or_update_graph(**kwargs)
        if result.get("status") == "error":
            import sys

            print(f"crg graph build failed: {result.get('error')}", file=sys.stderr)
    elif action == "embed":
        result = embed_graph(repo_root=args.repo_root)
    elif action == "stats":
        result = list_graph_stats(repo_root=args.repo_root)
    elif action == "export":
        result = export_graph_dispatch(
            format=args.format,
            output_path=args.output_path,
            repo_root=args.repo_root,
        )
    elif action == "import":
        result = import_graph_dispatch(
            import_path=args.input_path,
            repo_root=args.repo_root,
        )
    elif action == "import-scip":
        result = import_scip_dispatch(
            import_path=args.scip_path or args.input_path,
            repo_root=args.repo_root,
        )
    elif action == "summarize":
        result = summarize_graph_dispatch(
            repo_root=args.repo_root,
            max_nodes=args.max_nodes,
        )
    elif action == "watch":
        from .incremental import watch

        store, root = _get_store(args.repo_root)
        try:
            watch(root, store, idle_timeout=args.idle_timeout)
        finally:
            store.close()
        return 0
    else:  # pragma: no cover
        result = {"error": f"Unknown graph action: {action}"}

    return _print_result(result)


# ---------------------------------------------------------------------------
# 2. query subcommand
# ---------------------------------------------------------------------------


def _configure_query(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "query_action",
        choices=[
            "query",
            "search",
            "impact",
            "large_functions",
            "spot_check",
            "renamed_in_diff",
            "diff",
            "communities",
        ],
        help="Query action to run",
    )
    p.add_argument(
        "--pattern",
        default="callers_of",
        choices=[
            "callers_of",
            "callees_of",
            "imports_of",
            "importers_of",
            "children_of",
            "tests_for",
            "inheritors_of",
            "file_summary",
        ],
        help="Query pattern (for query action)",
    )
    p.add_argument(
        "--target",
        default="",
        help="Target symbol or file path for query action",
    )
    p.add_argument(
        "--search-query",
        default="",
        help="Search text or symbol name for search action",
    )
    p.add_argument(
        "--changed-files",
        nargs="*",
        default=None,
        help="Changed file paths for impact analysis",
    )
    p.add_argument(
        "--max-results",
        type=int,
        default=500,
        help="Maximum impact results",
    )
    p.add_argument(
        "--max-payload-bytes",
        type=int,
        default=500_000,
        help="Soft impact response-size cap",
    )
    p.add_argument(
        "--base",
        default="HEAD~1",
        help="Git base ref for impact/renamed_in_diff",
    )
    p.add_argument(
        "--from-sha",
        default="",
        help="Base commit SHA for graph diff",
    )
    p.add_argument(
        "--to-sha",
        default="",
        help="Target commit SHA for graph diff",
    )
    p.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path",
    )
    p.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Maximum traversal depth",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Result count ceiling",
    )
    p.add_argument(
        "--kind",
        default=None,
        help="Filter by node kind (function, class, file, etc.)",
    )
    p.add_argument(
        "--min-lines",
        type=int,
        default=50,
        help="Line count threshold for large_functions",
    )
    p.add_argument(
        "--file-path-pattern",
        default=None,
        help="Filter large functions by file path substring",
    )
    p.add_argument(
        "--n",
        type=int,
        default=5,
        help="Number of random callsites for spot_check",
    )
    p.add_argument(
        "--context-lines",
        type=int,
        default=2,
        help="Source lines around spot-check callsites",
    )
    p.add_argument(
        "--repo",
        default="",
        help="Scope query to a specific federated repo_id",
    )
    p.add_argument(
        "--languages",
        nargs="*",
        default=None,
        help="Filter by programming language(s)",
    )
    p.add_argument(
        "--as-of",
        default="",
        help="Temporal commit SHA",
    )
    p.add_argument(
        "--resolution",
        type=float,
        default=1.0,
        help="Leiden modularity resolution for communities",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for communities",
    )


def _handle_query(args: argparse.Namespace) -> int:
    from .tools import (
        diff_graph,
        find_large_functions,
        get_communities,
        get_impact_radius,
        query_graph,
        renamed_in_diff,
        semantic_search_nodes,
        spot_check_last_callers,
    )

    action = args.query_action
    if action == "query":
        result = query_graph(
            pattern=args.pattern,
            target=args.target,
            repo_root=args.repo_root,
            repo=args.repo,
            languages=args.languages,
            as_of=args.as_of,
        )
    elif action == "search":
        limit = args.limit if args.limit is not None else 20
        result = semantic_search_nodes(
            query=args.search_query,
            repo_root=args.repo_root,
            limit=limit,
            kind=args.kind,
            repo=args.repo,
            as_of=args.as_of,
        )
    elif action == "impact":
        result = get_impact_radius(
            changed_files=args.changed_files,
            base=args.base,
            repo_root=args.repo_root,
            max_depth=args.max_depth,
            max_results=args.max_results,
            max_payload_bytes=args.max_payload_bytes,
            repo=args.repo,
            as_of=args.as_of,
        )
    elif action == "large_functions":
        limit = args.limit if args.limit is not None else 50
        kind = args.kind if args.kind is not None else "function"
        result = find_large_functions(
            min_lines=args.min_lines,
            kind=kind,
            file_path_pattern=args.file_path_pattern,
            repo_root=args.repo_root,
            limit=limit,
            repo=args.repo,
        )
    elif action == "spot_check":
        result = spot_check_last_callers(
            n=args.n,
            repo_root=args.repo_root,
            context_lines=args.context_lines,
        )
    elif action == "renamed_in_diff":
        base = args.base if args.base is not None else "HEAD~1"
        result = renamed_in_diff(
            base=base,
            repo_root=args.repo_root,
        )
    elif action == "diff":
        result = diff_graph(
            from_sha=args.from_sha,
            to_sha=args.to_sha,
            repo_root=args.repo_root,
            repo=args.repo,
        )
    elif action == "communities":
        result = get_communities(
            resolution=args.resolution,
            seed=args.seed,
            limit=args.limit if args.limit is not None else 20,
            repo_root=args.repo_root,
            as_of=args.as_of,
        )
    else:  # pragma: no cover
        result = {"error": f"Unknown query action: {action}"}

    return _print_result(result)


# ---------------------------------------------------------------------------
# 3. review subcommand
# ---------------------------------------------------------------------------


def _configure_review(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "review_action",
        choices=["context", "delta", "tests"],
        help="Review action to run",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8000,
        help="Token budget for review context (context only)",
    )
    p.add_argument(
        "--changed-files",
        nargs="*",
        default=None,
        help="Changed file paths for review context",
    )
    p.add_argument(
        "--base",
        default="HEAD~1",
        help="Git base ref for review context",
    )
    p.add_argument(
        "--from-sha",
        default="",
        help="Base commit SHA for review delta",
    )
    p.add_argument(
        "--to-sha",
        default="",
        help="Target commit SHA for review delta",
    )
    p.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path",
    )
    p.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Maximum traversal depth",
    )
    p.add_argument(
        "--repo",
        default="",
        help="Scope to a specific federated repo_id",
    )
    p.add_argument(
        "--languages",
        nargs="*",
        default=None,
        help="Filter by programming language(s)",
    )
    p.add_argument(
        "--no-ownership",
        dest="include_ownership",
        action="store_false",
        help="Skip the git ownership report (context only)",
    )


def _handle_review(args: argparse.Namespace) -> int:
    from .tools import get_impacted_tests, get_review_context, review_delta

    action = args.review_action
    if action == "context":
        ctx_kwargs: dict[str, Any] = {
            "changed_files": args.changed_files,
            "base": args.base,
            "repo_root": args.repo_root,
            "max_depth": args.max_depth,
            "repo": args.repo,
            "languages": args.languages,
        }
        if args.max_tokens != 8000:
            ctx_kwargs["max_tokens"] = args.max_tokens
        if not args.include_ownership:
            ctx_kwargs["include_ownership"] = False
        result = get_review_context(**ctx_kwargs)
    elif action == "tests":
        result = get_impacted_tests(
            changed_files=args.changed_files,
            base=args.base,
            repo_root=args.repo_root,
            max_depth=max(3, args.max_depth),
            repo=args.repo,
        )
    elif action == "delta":
        result = review_delta(
            from_sha=args.from_sha,
            to_sha=args.to_sha,
            repo_root=args.repo_root,
            repo=args.repo,
        )
    else:  # pragma: no cover
        result = {"error": f"Unknown review action: {action}"}

    return _print_result(result)


# ---------------------------------------------------------------------------
# 4. security subcommand
# ---------------------------------------------------------------------------


def _configure_security(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "security_action",
        choices=["scan", "report", "suppress", "rule_list", "paths"],
        help="Security action to run",
    )
    p.add_argument(
        "--scope",
        choices=["all", "impact"],
        default="all",
        help="Security scan scope (scan only)",
    )
    p.add_argument(
        "--base",
        default="HEAD~1",
        help="Git base ref when --scope=impact",
    )
    p.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Max taint call depth (paths only)",
    )
    p.add_argument(
        "--source",
        default=None,
        help="Optional source filter substring (paths only)",
    )
    p.add_argument(
        "--sink",
        default=None,
        help="Optional sink filter substring (paths only)",
    )
    p.add_argument(
        "--engine",
        choices=["heuristic", "semgrep"],
        default="heuristic",
        help="Security scanning engine",
    )
    p.add_argument(
        "--format",
        choices=["json", "sarif"],
        default="json",
        help="Security report format",
    )
    p.add_argument(
        "--rule-id",
        default="",
        help="Rule ID to suppress or un-suppress",
    )
    p.add_argument(
        "--remove",
        action="store_true",
        default=False,
        help="Remove rule from suppression list instead of adding",
    )
    p.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path",
    )


def _handle_security(args: argparse.Namespace) -> int:
    from .tools import (
        security_report,
        security_rule_list,
        security_scan,
        security_suppress,
        security_taint_paths,
    )

    action = args.security_action
    if action == "scan":
        scan_kwargs: dict[str, Any] = {
            "engine": args.engine,
            "repo_root": args.repo_root,
        }
        if args.scope != "all":
            scan_kwargs["scope"] = args.scope
        if args.base != "HEAD~1":
            scan_kwargs["base"] = args.base
        result = security_scan(**scan_kwargs)
    elif action == "paths":
        result = security_taint_paths(
            repo_root=args.repo_root,
            max_depth=args.max_depth,
            source=args.source,
            sink=args.sink,
        )
    elif action == "report":
        result = security_report(
            format=args.format,
            repo_root=args.repo_root,
        )
    elif action == "suppress":
        result = security_suppress(
            rule_id=args.rule_id,
            remove=args.remove,
            repo_root=args.repo_root,
        )
    elif action == "rule_list":
        result = security_rule_list(
            engine=args.engine,
        )
    else:  # pragma: no cover
        result = {"error": f"Unknown security action: {action}"}

    return _print_result(result)


# ---------------------------------------------------------------------------
# Host control plane (hull-core pattern): server/token/config/db
# ---------------------------------------------------------------------------


def _configure_server(sub: argparse.ArgumentParser) -> None:
    server_sub = sub.add_subparsers(dest="server_command", required=True)
    start = server_sub.add_parser(
        "start", help="start the HTTP MCP server (blocking; Ctrl+C stops)"
    )
    start.add_argument("--host", default=None, help="bind host (default from config)")
    start.add_argument(
        "--port", type=int, default=None, help="bind port (default from config)"
    )


def _handle_server_start(args: argparse.Namespace) -> int:
    import sys

    from .config import ServerConfigError, load_instance_settings
    from .server import serve_main

    os.environ["MCP_TRANSPORT"] = "http"
    # run_http() bind precedence: MCP_HOST env > settings.server.host; --port
    # hands off via MCP_PORT (honored at server.py:986-989).
    settings = load_instance_settings()
    if args.host:
        os.environ["MCP_HOST"] = args.host
    if args.port:
        os.environ["MCP_PORT"] = str(args.port)
    # Security property carried over from the wp2-wip line: an
    # unauthenticated (no-auth) listener must never bind off-loopback.
    # Resolve the EFFECTIVE bind host the way run_http does.
    host = args.host or os.environ.get("MCP_HOST") or settings.server.host
    if (
        host
        and host not in {"localhost", "127.0.0.1", "::1"}
        and settings.server.auth == "no-auth"
    ):
        print(
            "crg refuses to start: auth = 'no-auth' only permits loopback "
            "binds; set [server] auth to 'token' or 'multi' for a shared "
            "listener",
            file=sys.stderr,
        )
        return 2
    try:
        serve_main()
    except KeyboardInterrupt:
        pass
    except ServerConfigError as exc:
        # Backstop: the no-auth loopback refusal also lives on the shared
        # run_http path; surface it with the same message and rc as the
        # pre-check above if config flips between the two.
        print(f"crg refuses to start: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:  # e.g. no-auth non-loopback bind refusal
        if str(exc):
            print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _configure_token(sub: argparse.ArgumentParser) -> None:
    token_sub = sub.add_subparsers(dest="token_command", required=True)
    token_hash_p = token_sub.add_parser(
        "hash", help="mint a scrypt token_hash from a plaintext token"
    )
    token_hash_p.add_argument(
        "token", help="plaintext token (keep it out of shell history)"
    )


def _handle_token_hash(args: argparse.Namespace) -> int:
    from hull_core.auth.tokens import hash_token

    print(hash_token(args.token))
    return 0


def _configure_config(sub: argparse.ArgumentParser) -> None:
    config_sub = sub.add_subparsers(dest="config_command", required=True)
    init_p = config_sub.add_parser(
        "init", help="write the instance config.toml from the template"
    )
    init_p.add_argument(
        "--force", action="store_true", help="overwrite an existing config"
    )
    config_sub.add_parser("path", help="print the config file path")
    config_sub.add_parser(
        "show", help="print the effective config (template if absent)"
    )
    get_p = config_sub.add_parser("get", help="print one dotted config key")
    get_p.add_argument("key", help="dotted key, e.g. server.port")
    set_p = config_sub.add_parser(
        "set", help="rewrite one key in config.toml, keeping its comments"
    )
    set_p.add_argument("key", help="dotted key, e.g. server.port")
    set_p.add_argument("value", help="new value (quoted string when not TOML)")


def _handle_config_init(args: argparse.Namespace) -> int:
    import sys

    from hull_core.config.settings import write_default_config

    from .config import crg_config_dir

    try:
        path = write_default_config(config_dir=crg_config_dir(), force=args.force)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {path}")
    return 0


def _handle_config_path(_args: argparse.Namespace) -> int:
    from .config import crg_config_dir

    print(crg_config_dir() / "config.toml")
    return 0


def _handle_config_show(_args: argparse.Namespace) -> int:

    from hull_core.config.settings import CONFIG_TEMPLATE

    from .config import crg_config_dir

    path = crg_config_dir() / "config.toml"
    if path.is_file():
        print(path.read_text(encoding="utf-8"), end="")
    else:
        print(CONFIG_TEMPLATE, end="")
    return 0


def _handle_config_get(args: argparse.Namespace) -> int:
    import sys
    import tomllib

    from hull_core.config.tomledit import (
        ConfigError,
        format_value,
        get_value,
        looks_secret,
    )

    from .config import crg_config_dir

    path = crg_config_dir() / "config.toml"
    try:
        value = get_value(path, args.key)
    except (ConfigError, tomllib.TOMLDecodeError) as exc:
        hint = "" if path.is_file() else " (run `crg config init`)"
        print(f"error: {exc}{hint}", file=sys.stderr)
        return 2
    if looks_secret(args.key):
        print("*** (value not echoed)")
    else:
        print(format_value(value))
    return 0


def _handle_config_set(args: argparse.Namespace) -> int:
    import sys
    import tomllib

    from hull_core.config.tomledit import (
        ConfigError,
        looks_secret,
        set_value,
        toml_scalar,
    )

    from .config import crg_config_dir

    path = crg_config_dir() / "config.toml"
    try:
        set_value(path, args.key, args.value)
    except (ConfigError, tomllib.TOMLDecodeError) as exc:
        hint = "" if path.is_file() else " (run `crg config init`)"
        print(f"error: {exc}{hint}", file=sys.stderr)
        return 2
    shown = (
        "*** (value not echoed)" if looks_secret(args.key) else toml_scalar(args.value)
    )
    print(f"set {args.key} = {shown} in {path}")
    return 0


def _configure_db(sub: argparse.ArgumentParser) -> None:
    db_sub = sub.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("path", help="print the repo-local graph.db path")


def _handle_db_path(_args: argparse.Namespace) -> int:
    from .incremental import find_project_root, get_db_path

    print(get_db_path(find_project_root(None)))
    return 0


def _handle_config(args: argparse.Namespace) -> int:
    if args.config_command == "path":
        return _handle_config_path(args)
    if args.config_command == "show":
        return _handle_config_show(args)
    if args.config_command == "get":
        return _handle_config_get(args)
    if args.config_command == "set":
        return _handle_config_set(args)
    return _handle_config_init(args)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

_ConfigureParser = Callable[[argparse.ArgumentParser], None]
_Handler = Callable[[argparse.Namespace], int]


def _configure_watch(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path (auto-detected if omitted)",
    )
    p.add_argument(
        "--idle-timeout",
        type=float,
        default=1800.0,
        help="Seconds of inactivity before stopping watch (<= 0 disables timeout)",
    )


def _handle_watch(args: argparse.Namespace) -> int:
    from .incremental import watch
    from .tools import _get_store

    store, root = _get_store(args.repo_root)
    try:
        watch(root, store, idle_timeout=args.idle_timeout)
    finally:
        store.close()
    return 0


def _configure_status(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path (auto-detected if omitted)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON status",
    )


def _handle_status(args: argparse.Namespace) -> int:
    import sqlite3
    from pathlib import Path

    from .config import crg_config_dir
    from .incremental import find_project_root, get_db_path

    cfg_dir = crg_config_dir()
    cfg_file = cfg_dir / "config.toml"
    root = find_project_root(Path(args.repo_root) if args.repo_root else None)
    db_path = get_db_path(root)
    db_exists = db_path.is_file()
    db_size = db_path.stat().st_size if db_exists else 0

    node_count: int | None = None
    edge_count: int | None = None
    if db_exists:
        try:
            conn = sqlite3.connect(str(db_path))
            try:
                node_count = int(
                    conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
                )
                edge_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM edges WHERE valid_to_sha IS NULL"
                    ).fetchone()[0]
                )
            finally:
                conn.close()
        except sqlite3.Error:
            node_count = None
            edge_count = None

    payload: dict[str, Any] = {
        "tool": "crg",
        "version": _version(),
        "config_dir": str(cfg_dir),
        "config_file": str(cfg_file),
        "config_exists": cfg_file.is_file(),
        "repo_root": str(root),
        "db_path": str(db_path),
        "db_exists": db_exists,
        "db_size_bytes": db_size,
        "nodes": node_count,
        "edges": edge_count,
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"crg {payload['version']}")
    print(
        f"config: {cfg_file} ({'present' if cfg_file.is_file() else 'not initialized'})"
    )
    print(f"repo_root: {root}")
    if db_exists:
        counts = (
            f"{node_count} nodes, {edge_count} edges"
            if node_count is not None and edge_count is not None
            else "unreadable"
        )
        print(f"graph_db: {db_path} ({db_size} bytes, {counts})")
    else:
        print(f"graph_db: {db_path} (not built)")
    return 0


def _configure_doctor(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--repo-root",
        default=None,
        help="Repository root path (auto-detected if omitted)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON diagnostics",
    )


def _doctor_checks(repo_root: str | None) -> list[dict[str, str]]:
    import sqlite3
    import sys
    import tomllib
    from pathlib import Path

    from .config import crg_config_dir
    from .incremental import find_project_root, get_db_path

    checks: list[dict[str, str]] = []
    py_ver = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    checks.append(
        {
            "name": "python",
            "status": "ok" if sys.version_info >= (3, 11) else "fail",
            "detail": f"Python {py_ver}",
        }
    )

    try:
        mem = sqlite3.connect(":memory:")
        try:
            mem.execute("CREATE VIRTUAL TABLE _fts_probe USING fts5(body)")
        finally:
            mem.close()
        checks.append(
            {
                "name": "sqlite_fts5",
                "status": "ok",
                "detail": f"SQLite {sqlite3.sqlite_version} with FTS5",
            }
        )
    except sqlite3.Error as exc:
        checks.append({"name": "sqlite_fts5", "status": "fail", "detail": str(exc)})

    try:
        from .parser import SUPPORTED_LANGUAGES

        checks.append(
            {
                "name": "tree_sitter",
                "status": "ok" if SUPPORTED_LANGUAGES else "fail",
                "detail": f"{len(SUPPORTED_LANGUAGES)} languages registered",
            }
        )
    except Exception as exc:  # pragma: no cover - defensive import guard
        checks.append({"name": "tree_sitter", "status": "fail", "detail": str(exc)})

    cfg_file = crg_config_dir() / "config.toml"
    if cfg_file.is_file():
        try:
            tomllib.loads(cfg_file.read_text(encoding="utf-8"))
            checks.append({"name": "config", "status": "ok", "detail": str(cfg_file)})
        except (OSError, tomllib.TOMLDecodeError) as exc:
            checks.append(
                {"name": "config", "status": "fail", "detail": f"{cfg_file}: {exc}"}
            )
    else:
        checks.append(
            {
                "name": "config",
                "status": "warn",
                "detail": f"{cfg_file} not initialized (run `crg config init`)",
            }
        )

    root = find_project_root(Path(repo_root) if repo_root else None)
    db_path = get_db_path(root)
    if db_path.is_file():
        try:
            ro_uri = f"{db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(ro_uri, uri=True, timeout=2.0)
            try:
                conn.execute("SELECT 1 FROM nodes LIMIT 1").fetchall()
            finally:
                conn.close()
            checks.append({"name": "graph_db", "status": "ok", "detail": str(db_path)})
        except sqlite3.Error as exc:
            checks.append(
                {"name": "graph_db", "status": "fail", "detail": f"{db_path}: {exc}"}
            )
    else:
        checks.append(
            {
                "name": "graph_db",
                "status": "warn",
                "detail": f"{db_path} not built yet (run `crg graph build`)",
            }
        )
    return checks


def _handle_doctor(args: argparse.Namespace) -> int:
    checks = _doctor_checks(args.repo_root)
    statuses = {c["status"] for c in checks}
    overall = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "ok")
    payload = {
        "tool": "crg",
        "version": _version(),
        "status": overall,
        "checks": checks,
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"crg {payload['version']} doctor: {overall}")
        for chk in checks:
            print(f"[{chk['status'].upper()}] {chk['name']}: {chk['detail']}")
    return 1 if overall == "fail" else 0


#: One entry per leading positional argv[0]: (parser configurator, handler).
_SUBCOMMANDS: dict[str, tuple[_ConfigureParser, _Handler]] = {
    "config": (_configure_config, _handle_config),
    "db": (_configure_db, _handle_db_path),
    "doctor": (_configure_doctor, _handle_doctor),
    "graph": (_configure_graph, _handle_graph),
    "query": (_configure_query, _handle_query),
    "review": (_configure_review, _handle_review),
    "security": (_configure_security, _handle_security),
    "server": (_configure_server, _handle_server_start),
    "status": (_configure_status, _handle_status),
    "token": (_configure_token, _handle_token_hash),
    "watch": (_configure_watch, _handle_watch),
}

_REQUIRED_ARGS = "the following arguments are required: "


class _CliParser(argparse.ArgumentParser):
    """ArgumentParser that names the values an action chooses between.

    argparse reports a missing required positional or subcommand by its
    internal ``dest`` (``graph_action``, ``server_command``), which tells the
    reader nothing about the CLI. Append the choices the parser actually
    accepts and render a selector's internal name in words.
    """

    def error(self, message: str) -> NoReturn:
        if message.startswith(_REQUIRED_ARGS):
            message = _REQUIRED_ARGS + ", ".join(
                self._describe_required(dest.strip())
                for dest in message[len(_REQUIRED_ARGS) :].split(",")
            )
        super().error(message)

    def _describe_required(self, dest: str) -> str:
        action = next((a for a in self._actions if a.dest == dest), None)
        if action is None or not action.choices:
            return dest
        choices = ", ".join(map(str, action.choices))
        return f"{_selector_label(dest)} (choose one of: {choices})"


def _selector_label(dest: str) -> str:
    """Render ``graph_action``/``server_command`` as 'graph action'/'server command'."""
    for suffix in ("_action", "_command"):
        if dest.endswith(suffix):
            return f"{dest[: -len(suffix)]} {suffix[1:]}"
    return dest


def _named_summary(name: str, parser: argparse.ArgumentParser) -> str:
    """One nested subcommand as ``name [<token> --flag ...]``."""
    bits: list[str] = []
    for action in parser._actions:
        if _is_builtin_help(action):
            continue
        bits.extend(action.option_strings or [f"<{action.dest}>"])
    return f"{name} [{' '.join(bits)}]" if bits else name


def _is_builtin_help(action: argparse.Action) -> bool:
    """True for argparse's own ``-h/--help`` action (dest ``help``/``SUPPRESS``)."""
    return action.dest in {"help", argparse.SUPPRESS}


def _action_summary(parser: argparse.ArgumentParser) -> str:
    """Summarize a subparser's actions and flags for the top-level help table."""
    actions: list[str] = []
    flags: list[str] = []
    for action in parser._actions:
        if _is_builtin_help(action):
            continue
        if action.option_strings:
            flags.extend(action.option_strings)
        elif isinstance(action, argparse._SubParsersAction):
            actions.append(
                " | ".join(
                    _named_summary(name, nested)
                    for name, nested in action.choices.items()
                )
            )
        elif action.choices:
            actions.append(" | ".join(str(choice) for choice in action.choices))
        else:
            actions.append(f"<{action.dest}>")

    summary = ", ".join(actions)
    if flags:
        summary = f"{summary}; flags: {' '.join(flags)}" if summary else " ".join(flags)
    return summary


def _declared_parser(name: str, configure: _ConfigureParser) -> _CliParser:
    """Build a parser holding one subcommand's declarations (help source only)."""
    parser = _CliParser(prog=f"crg {name}")
    configure(parser)
    return parser


class _HelpFormatter(argparse.HelpFormatter):
    """HelpFormatter that never splits a flag such as ``--max-nodes`` in two."""

    def _split_lines(self, text: str, width: int) -> list[str]:
        text = self._whitespace_matcher.sub(" ", text).strip()
        return textwrap.wrap(
            text, width, break_long_words=False, break_on_hyphens=False
        )


def _build_parser() -> argparse.ArgumentParser:
    """Full CLI parser: renders ``--help`` and parses one dispatched subcommand."""
    parser = _CliParser(
        prog="crg",
        formatter_class=_HelpFormatter,
        description=(
            "Token-efficient code review knowledge graph: graph/query/review/"
            "security run against the local graph; server/token/config/db are "
            "the operator control plane."
        ),
        epilog=(
            "A bare `crg`, or any other leading-dash argv (e.g. --http), starts "
            "the MCP server and forwards those flags to it. Run `crg "
            "<subcommand> --help` for the full flag list of one subcommand."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"crg {_version()}",
        help="print the crg version and exit",
    )
    subparsers = parser.add_subparsers(dest="subcommand")
    for name, (configure, _handler) in _SUBCOMMANDS.items():
        # `help=` is fixed when the entry is added, so summarize the declared
        # actions/flags first; `configure` only calls add_argument, so the
        # summary cannot drift from the subparser that actually dispatches.
        summary = _action_summary(_declared_parser(name, configure))
        configure(subparsers.add_parser(name, help=summary))
    return parser


def main() -> int:
    """Route argv: server start vs. local subcommands.

    Same dispatch contract the shared core builder used to provide, now
    local: bare or leading-dash argv goes to the server (``_serve``),
    ``-h/--help`` and ``-V/--version`` answer for the CLI itself, a known
    leading subcommand is parsed by its subparser and handed to its handler,
    anything else is a clean rc-2 usage error.
    """
    import sys

    argv = sys.argv[1:]
    profile: str | None = None
    if argv and argv[0] == "--profile":
        if len(argv) < 2:
            print("crg: --profile requires a value", file=sys.stderr)
            return 2
        profile = argv[1]
        argv = argv[2:]
    elif argv and argv[0].startswith("--profile="):
        profile = argv[0].split("=", 1)[1]
        argv = argv[1:]

    prev_profile = os.environ.get("CRG_PROFILE")
    if profile is not None:
        from hull_core import validate_profile

        try:
            os.environ["CRG_PROFILE"] = validate_profile(profile)
        except ValueError as exc:
            print(f"crg: {exc}", file=sys.stderr)
            return 2

    try:
        return _dispatch_argv(argv)
    finally:
        if profile is not None:
            if prev_profile is None:
                os.environ.pop("CRG_PROFILE", None)
            else:
                os.environ["CRG_PROFILE"] = prev_profile


def _dispatch_argv(argv: list[str]) -> int:
    import sys

    if not argv:
        rc = _serve([])
        return 0 if rc is None else rc

    # Intercept bare flags before argparse: -h/--help/--version must print
    # and exit instead of starting (and blocking on) the stdio server, and
    # any other leading dash is passed through to the server untouched.
    if argv[0] in ("-h", "--help"):
        print(_build_parser().format_help(), end="")
        return 0
    if argv[0] in ("--version", "-V"):
        print(f"crg {_version()}")
        return 0
    if argv[0].startswith("-"):
        rc = _serve(argv)
        return 0 if rc is None else rc

    if argv[0] not in _SUBCOMMANDS:
        names = ", ".join(_SUBCOMMANDS)
        print(
            f"crg: unknown subcommand {argv[0]!r} (expected one of: {names})",
            file=sys.stderr,
        )
        return 2

    namespace = _build_parser().parse_args(argv)
    return _SUBCOMMANDS[namespace.subcommand][1](namespace)


if __name__ == "__main__":
    main()
