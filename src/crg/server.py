"""MCP server entry point for Better Code Review Graph.

6-tool architecture: graph + query + review (3 main) + config + security
+ help.
Run as: crg serve
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from importlib.resources import files
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp_tasks import TasksExtension
from hull_core.server import attach_skills_provider, build_task_config
from mcp.types import ToolAnnotations

from .config import settings
from .embeddings import EmbeddingStore, describe_backend_selection
from .incremental import get_db_path
from .tools import (
    build_or_update_graph,
    diff_graph,
    embed_graph,
    export_graph_dispatch,
    find_large_functions,
    get_communities,
    get_docs_section,
    get_impact_radius,
    get_impacted_tests,
    get_review_context,
    import_graph_dispatch,
    import_scip_dispatch,
    list_graph_stats,
    query_graph,
    renamed_in_diff,
    review_delta,
    security_report,
    security_rule_list,
    security_scan,
    security_suppress,
    security_taint_paths,
    semantic_search_nodes,
    spot_check_last_callers,
    summarize_graph_dispatch,
)

_default_repo_root: str | None = None


def _json(obj: object) -> str:
    """Serialize to JSON string."""
    return json.dumps(obj, indent=2)


def _resolve_version() -> str:
    """Resolve the installed package version, falling back to 'dev'."""
    for name in ("n24q02m-crg", "better-code-review-graph"):
        try:
            return pkg_version(name)
        except PackageNotFoundError:
            pass
    return "dev"


_pkg_version = _resolve_version()

logger = logging.getLogger(__name__)


def _register_spec(**kwargs: Any) -> None:
    """Đăng ký spec embedding qua public API của fastretrieval."""
    from fastretrieval import CustomModelSpec

    CustomModelSpec(**kwargs).register()


def _built_in_model_ids() -> set[str]:
    """Đọc các model built-in từ registry, không suy luận theo tên."""
    from .embeddings import _supported_local_model_ids

    return set(_supported_local_model_ids())


def _maybe_register_custom_embed(local_model: str) -> None:
    """Đăng ký model embedding local theo registry hoặc manifest hợp lệ.

    ID built-in được lấy từ registry của fastretrieval. Thư mục artifact phải
    có manifest đầy đủ; ID bên ngoài không có manifest chỉ được đăng ký khi
    người dùng khai báo rõ dimension, pooling và normalization qua LOCAL_*.
    """
    local_model = local_model.strip()
    if not local_model:
        return

    built_in_ids = {model_id.casefold() for model_id in _built_in_model_ids()}
    if local_model.casefold() in built_in_ids:
        return

    model_dir = Path(local_model).expanduser()
    if model_dir.exists() and not model_dir.is_dir():
        raise ValueError(
            f"Custom local embedding path {model_dir} must be a model ID or directory"
        )

    manifest_path = model_dir / "fastretrieval-manifest.json"
    if model_dir.is_dir():
        if not manifest_path.is_file():
            raise ValueError(
                f"Custom local embedding directory {model_dir} requires "
                "fastretrieval-manifest.json"
            )

        from fastretrieval.contract import ModelContract

        contract = ModelContract.from_manifest(manifest_path)
        if contract.model_id.casefold() in built_in_ids:
            return
        _register_spec(
            **contract.to_custom_model_spec_kwargs(
                model_file=settings.local_embedding_model_file,
                hf=contract.source,
            )
        )
        logger.info(
            "Registered manifest-backed local embedding model %r (dim=%s, pooling=%s)",
            contract.model_id,
            contract.output_dim,
            contract.pooling,
        )
        return

    if settings.local_embedding_dim <= 0:
        logger.error(
            "Custom local embedding model %r requires a valid manifest or "
            "LOCAL_EMBEDDING_DIM > 0; skipping registration.",
            local_model,
        )
        return

    try:
        _register_spec(
            model_id=local_model,
            hf=local_model,
            model_file=settings.local_embedding_model_file,
            dim=settings.local_embedding_dim,
            pooling=settings.local_embedding_pooling.strip().upper(),
            normalization=settings.local_embedding_normalize,
        )
        logger.info(
            "Registered custom local embedding model %r (dim=%s, pooling=%s)",
            local_model,
            settings.local_embedding_dim,
            settings.local_embedding_pooling,
        )
    except ValueError as exc:
        # Chỉ duplicate registration là idempotent; config invalid phải fail closed.
        if "already registered" not in str(exc).lower():
            raise
        logger.debug("Custom embedding registration skipped: %s", exc)


def _resolve_skills_dir() -> Path | None:
    """Resolve the bundled ``skills/`` directory (wheel resource first, repo fallback)."""
    try:
        ref = files("crg").joinpath("skills")
        if isinstance(ref, Path) and ref.is_dir():
            return ref
    except (ModuleNotFoundError, OSError):
        pass
    fallback = Path(__file__).resolve().parent.parent.parent / "skills"
    if fallback.is_dir():
        return fallback
    return None


def _register_mcp_extensions(server: FastMCP) -> None:
    """Wire MCP 2026-07-28 extensions (Skills + Tasks) on ``server``."""
    server.add_extension(TasksExtension())
    skills_dir = _resolve_skills_dir()
    if skills_dir is not None:
        attach_skills_provider(server, skills_dir)
    else:
        logger.warning(
            "Skills directory not found; skipping Skills provider registration."
        )


mcp = FastMCP(
    "crg",
    version=_pkg_version,
    instructions=(
        "Persistent incremental knowledge graph for token-efficient, "
        "context-aware code reviews. 6 tools: graph (build/embed/stats), "
        "query (search/impact/patterns), review (code review context), "
        "config (status/set/setup_*), security (scan/report/rule_list), "
        "help (full docs)."
    ),
)
_register_mcp_extensions(mcp)


# ---------------------------------------------------------------------------
# Tool 1: graph -- lifecycle (build, update, stats, embed)
# ---------------------------------------------------------------------------


def graph(
    action: str,
    full_rebuild: bool = False,
    base: str = "HEAD~1",
    repo_root: str | None = None,
    format: str = "graphml",
    output_path: str | None = None,
    import_path: str | None = None,
    max_nodes: int = 500,
    roots: list[str] | None = None,
) -> dict[str, Any]:
    """Build, update, and manage the code knowledge graph.

    Actions (required params -> optional):
    - build (-> full_rebuild=false, base="HEAD~1", repo_root, roots): Parse source and build graph.
        ``roots`` (Phase 2 Task 10) optionally federates additional repo
        directories into the same graph DB; each is registered in the
        :class:`RepoRegistry` and its files are tagged with the
        corresponding ``repo_id``. Pair with ``query`` action's ``repo``
        kwarg to scope subsequent queries.
    - update (-> base="HEAD~1", repo_root): Incremental update (alias for build)
    - stats (-> repo_root): Node/edge counts, languages, embedding status
    - embed (-> repo_root): Compute vector embeddings for semantic search
    - export (-> format='graphml', output_path=None, repo_root): Export graph
        in graphml | json-ld | dot | cypher | crg format. Writes to output_path
        when provided, otherwise returns payload inline. ``crg`` (Task 6) is
        the only format that round-trips back into a store via ``import``.
    - import (-> import_path, repo_root): Merge a `crg`-format export (from
        ``export`` action, ``format='crg'``) into the current repo's graph.
        Imported node/edge ids are namespaced by the exporting repo_id so
        they never collide with locally-parsed nodes; re-importing the same
        file is idempotent. Built for artifact portability (build+export on
        a CI runner, import on a laptop).
    - summarize (-> max_nodes=500, repo_root): Generate LLM summaries for
        Function nodes. Models come from the [models.chat] cell (OpenRouter
        pre-wired default). No-op when no summary model is configured;
        provider credentials alone do not enable summaries.
        Cost-capped via max_nodes (default 500 LLM calls per invocation).
    """
    match action:
        case "build":
            return build_or_update_graph(
                full_rebuild=full_rebuild,
                repo_root=repo_root,
                base=base,
                roots=roots,
            )
        case "update":
            return build_or_update_graph(
                full_rebuild=False, repo_root=repo_root, base=base
            )
        case "stats":
            return list_graph_stats(repo_root=repo_root)
        case "embed":
            return embed_graph(repo_root=repo_root)
        case "export":
            return export_graph_dispatch(
                repo_root=repo_root, format=format, output_path=output_path
            )
        case "import":
            return import_graph_dispatch(repo_root=repo_root, import_path=import_path)
        case "import_scip" | "import-scip":
            return import_scip_dispatch(repo_root=repo_root, import_path=import_path)
        case "summarize":
            return summarize_graph_dispatch(repo_root=repo_root, max_nodes=max_nodes)
        case _:
            import difflib

            valid_actions = [
                "build",
                "embed",
                "export",
                "import",
                "import_scip",
                "stats",
                "summarize",
                "update",
            ]
            closest = difflib.get_close_matches(action, valid_actions, n=1)
            suggestion = f" Did you mean '{closest[0]}'?" if closest else ""
            return {
                "error": f"Unknown action '{action}'.{suggestion}",
                "valid_actions": valid_actions,
            }


@mcp.tool(
    name="graph",
    description=(
        "Build and manage the code knowledge graph. "
        "Actions: build (full_rebuild, base, repo_root), update (base, repo_root), "
        "stats (repo_root), embed (repo_root), "
        "export (format, output_path, repo_root), "
        "import (import_path, repo_root), "
        "import_scip (import_path, repo_root), "
        "summarize (max_nodes, repo_root). "
        "Use `help` tool for full docs."
    ),
    annotations=ToolAnnotations(
        title="Graph",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    task=build_task_config("optional"),
)
async def _graph_mcp_tool(
    action: str,
    full_rebuild: bool = False,
    base: str = "HEAD~1",
    repo_root: str | None = None,
    format: str = "graphml",
    output_path: str | None = None,
    import_path: str | None = None,
    max_nodes: int = 500,
    roots: list[str] | None = None,
) -> dict[str, Any]:
    """MCP entry point for ``graph`` with optional background Tasks support."""
    return await asyncio.to_thread(
        graph,
        action=action,
        full_rebuild=full_rebuild,
        base=base,
        repo_root=repo_root,
        format=format,
        output_path=output_path,
        import_path=import_path,
        max_nodes=max_nodes,
        roots=roots,
    )


# ---------------------------------------------------------------------------
# Tool 2: query -- read operations (query, search, impact, large_functions,
#         spot_check, renamed_in_diff, diff)
# ---------------------------------------------------------------------------


@mcp.tool(
    description=(
        "Query the code knowledge graph for relationships, search, and impact analysis. "
        "Actions: query (pattern, target), search (search_query), impact (changed_files|base), "
        "large_functions (min_lines), spot_check (n -- random callsite snippets from "
        "last callers_of/callees_of/inheritors_of/importers_of result), "
        "renamed_in_diff (base -- symbols whose callsite line shifted vs base ref), "
        "diff (from_sha, to_sha -- nodes added/removed/modified between two commit SHAs), "
        "communities (resolution, seed, limit -- Leiden clusters of tightly linked code "
        "with modularity). "
        "Use `help` tool for full docs."
    ),
    annotations=ToolAnnotations(
        title="Query",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def query(
    action: str,
    # query params
    pattern: str | None = None,
    target: str | None = None,
    # search params
    search_query: str | None = None,
    kind: str | None = None,
    limit: int = 20,
    # impact params
    changed_files: list[str] | None = None,
    max_depth: int = 2,
    max_results: int = 500,
    max_payload_bytes: int = 500_000,
    base: str = "HEAD~1",
    direction: str = "both",
    edge_kinds: list[str] | None = None,
    min_confidence: float = 0.0,
    # large_functions params
    min_lines: int = 50,
    file_path_pattern: str | None = None,
    # tests_for params (D16)
    languages: list[str] | None = None,
    # spot_check params (#318)
    n: int = 3,
    context_lines: int = 2,
    # communities params
    resolution: float = 1.0,
    seed: int = 0,
    # common
    repo_root: str | None = None,
    # Phase 2 Task 10 — cross-cutting repo filter
    repo: str = "",
    # Phase 3 Task 9 — temporal cross-cutting params
    as_of: str = "",
    from_sha: str = "",
    to_sha: str = "",
) -> dict[str, Any]:
    """Query the code knowledge graph for relationships, search, and impact analysis.

    Actions (required params -> optional):
    - query (pattern, target -> repo_root, languages, repo): Predefined graph queries
      pattern: callers_of | callees_of | imports_of | importers_of | children_of | tests_for | inheritors_of | file_summary
      languages: filter `tests_for` results to listed languages (D16, fixes #340)
      repo: Phase 2 Task 10 — when non-empty, scope to that ``repo_id``
        (e.g. ``repo='repo_a-aaaaaaaa'``). Default ``""`` queries every
        federated repo.
    - search (search_query -> kind, limit=20, repo_root, repo): Search nodes by name/keyword/vector
    - impact (-> changed_files, max_depth=2, max_results=500, base="HEAD~1", repo_root, repo): Blast radius analysis
    - large_functions (-> min_lines=50, kind, file_path_pattern, limit=20, repo_root, repo): Find oversized functions
    - communities (-> resolution=1.0, seed=0, limit=20, repo_root, as_of): Leiden
      community detection over the indexed graph; returns modularity, community
      sizes, top members and files. Same seed and graph give the same result.

    For `query` action with `callers_of`/`callees_of`, the `not_found` response
    includes a `reason` field (`no_such_symbol` | `symbol_not_indexed` |
    `ambiguous_unqualified`) plus `indexed_kinds`, `indexed_under`, and `hint`
    advisory fields (D15, fixes #339).
    """
    match action:
        case "query":
            if not pattern:
                return {
                    "error": "pattern is required for query action",
                    "valid_patterns": [
                        "callers_of",
                        "callees_of",
                        "imports_of",
                        "importers_of",
                        "children_of",
                        "tests_for",
                        "inheritors_of",
                        "file_summary",
                    ],
                }
            if not target:
                return {"error": "target is required for query action"}
            return query_graph(
                pattern=pattern,
                target=target,
                repo_root=repo_root,
                languages=languages,
                repo=repo,
                as_of=as_of,
            )
        case "search":
            if not search_query:
                return {"error": "search_query is required for search action"}
            return semantic_search_nodes(
                query=search_query,
                kind=kind,
                limit=limit,
                repo_root=repo_root,
                repo=repo,
                as_of=as_of,
            )
        case "impact":
            impact_kwargs: dict[str, Any] = {
                "changed_files": changed_files,
                "max_depth": max_depth,
                "max_results": max_results,
                "repo_root": repo_root,
                "base": base,
                "max_payload_bytes": max_payload_bytes,
                "repo": repo,
                "as_of": as_of,
            }
            if direction != "both":
                impact_kwargs["direction"] = direction
            if edge_kinds is not None:
                impact_kwargs["edge_kinds"] = edge_kinds
            if min_confidence != 0.0:
                impact_kwargs["min_confidence"] = min_confidence
            return get_impact_radius(**impact_kwargs)
        case "large_functions":
            return find_large_functions(
                min_lines=min_lines,
                kind=kind,
                file_path_pattern=file_path_pattern,
                limit=limit,
                repo_root=repo_root,
                repo=repo,
            )
        case "spot_check":
            return spot_check_last_callers(
                n=n,
                repo_root=repo_root,
                context_lines=context_lines,
            )
        case "renamed_in_diff":
            return renamed_in_diff(
                base=base,
                changed_files=changed_files,
                repo_root=repo_root,
            )
        case "diff":
            return diff_graph(
                repo_root=repo_root,
                from_sha=from_sha,
                to_sha=to_sha,
                repo=repo,
            )
        case "communities":
            return get_communities(
                resolution=resolution,
                seed=seed,
                limit=limit,
                repo_root=repo_root,
                as_of=as_of,
            )
        case _:
            import difflib

            valid_actions = [
                "communities",
                "diff",
                "impact",
                "large_functions",
                "query",
                "renamed_in_diff",
                "search",
                "spot_check",
            ]
            closest = difflib.get_close_matches(action, valid_actions, n=1)
            suggestion = f" Did you mean '{closest[0]}'?" if closest else ""
            return {
                "error": f"Unknown action '{action}'.{suggestion}",
                "valid_actions": valid_actions,
            }


# ---------------------------------------------------------------------------
# Tool 3: review -- token-efficient code review context
# ---------------------------------------------------------------------------


@mcp.tool(
    description=(
        "Generate token-efficient review context for code changes. "
        "Actions: context (default — auto-detects changed files from git diff, returns "
        "structural summary, impacted nodes, source snippets, and review guidance), "
        "delta (from_sha, to_sha — wraps the `query.diff` buckets and, when "
        "show_line_shifts=true, surfaces qualified_names whose line_start moved "
        "between the two commits for refactor auditing). "
        "Context params: changed_files (auto), max_depth=2, include_source=true, max_lines_per_file=200, base='HEAD~1', repo_root (auto). "
        "Delta params: from_sha, to_sha, show_line_shifts=false, repo, repo_root. "
        "Use `help` tool for full docs."
    ),
    annotations=ToolAnnotations(
        title="Review",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def review(
    action: str = "context",
    changed_files: list[str] | None = None,
    max_depth: int = 2,
    include_source: bool = True,
    max_lines_per_file: int = 200,
    base: str = "HEAD~1",
    repo_root: str | None = None,
    languages: list[str] | None = None,
    repo: str = "",
    max_tokens: int = 8000,
    include_ownership: bool = True,
    # Phase 3 Task 10 — review.delta params
    from_sha: str = "",
    to_sha: str = "",
    show_line_shifts: bool = False,
) -> dict[str, Any]:
    """Generate focused review context for code changes.

    Actions:

    * ``context`` (default): Auto-detects changed files from git diff
      and returns the structural summary + impacted nodes/files +
      source snippets + review guidance produced by
      :func:`get_review_context`. This is the original review tool
      behaviour — calls without an explicit ``action`` continue to
      hit this path.
    * ``delta``: Wraps :func:`review_delta`. Given ``from_sha`` and
      ``to_sha``, returns the ``diff`` buckets (added / removed /
      modified) and, when ``show_line_shifts=True``, an extra
      ``line_shifts`` list of ``{qualified_name, before_line,
      after_line}`` entries for refactor auditing (Phase 3 Task 10).

    Args:
        action: ``context`` (default) or ``delta``.
        changed_files: ``context`` action — files to review (auto-detected
            from git if omitted).
        max_depth: ``context`` action — impact radius depth (default: 2).
        include_source: ``context`` action — include source code snippets
            (default: true).
        max_lines_per_file: ``context`` action — max source lines per file
            (default: 200).
        base: ``context`` action — git ref for change detection
            (default: ``HEAD~1``).
        repo_root: Repository root path (auto-detected). Both actions.
        languages: ``context`` action — optional list of language names
            (e.g. ``["python"]``) to scope the ``untested_functions``
            list. Excludes functions whose language doesn't match. Fixes
            false positives on cross-language repos (D16, fixes #340).
        repo: Phase 2 Task 10 — when non-empty, scope to nodes whose
            ``repo_id`` matches (e.g. ``repo='repo_a-aaaaaaaa'``).
            Default ``""`` includes every federated repo. Both actions.
        include_ownership: ``context`` action -- add the git ownership
            report (suggested reviewers, bus-factor risks, churn hotspots,
            change coupling) and its guidance lines (default: true).
        from_sha: ``delta`` action — earlier commit SHA. Required.
        to_sha: ``delta`` action — later commit SHA. Required.
        show_line_shifts: ``delta`` action — when True, include nodes
            whose ``line_start`` moved between ``from_sha`` and
            ``to_sha`` in the response (default False).
    """
    match action:
        case "context":
            ctx_kwargs: dict[str, Any] = {
                "changed_files": changed_files,
                "max_depth": max_depth,
                "include_source": include_source,
                "max_lines_per_file": max_lines_per_file,
                "repo_root": repo_root,
                "base": base,
                "languages": languages,
                "repo": repo,
            }
            if max_tokens != 8000:
                ctx_kwargs["max_tokens"] = max_tokens
            if not include_ownership:
                ctx_kwargs["include_ownership"] = False
            return get_review_context(**ctx_kwargs)
        case "tests":
            return get_impacted_tests(
                changed_files=changed_files,
                max_depth=max(3, max_depth),
                repo_root=repo_root,
                base=base,
                repo=repo,
            )
        case "delta":
            return review_delta(
                repo_root=repo_root,
                from_sha=from_sha,
                to_sha=to_sha,
                show_line_shifts=show_line_shifts,
                repo=repo,
            )
        case _:
            import difflib

            valid_actions = ["context", "delta", "tests"]
            closest = difflib.get_close_matches(action, valid_actions, n=1)
            suggestion = f" Did you mean '{closest[0]}'?" if closest else ""
            return {
                "error": f"Unknown action '{action}'.{suggestion}",
                "valid_actions": valid_actions,
            }


# ---------------------------------------------------------------------------
# Tool 4: config (status, set, cache_clear, setup_*)
# ---------------------------------------------------------------------------


@mcp.tool(
    description=(
        "Server configuration, status, and model-cell setup. "
        "Actions: status (show state), set (key, value -- keys: log_level), "
        "cache_clear (wipe embeddings), "
        "setup_status (state + configured model cells), "
        "setup_start (where the host configures keys), "
        "setup_skip (local mode), setup_reset (reset to local), "
        "setup_complete (re-resolve from host config). "
        "Use `help` tool for full docs."
    ),
    annotations=ToolAnnotations(
        title="Config",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
async def config(
    action: str,
    key: str | None = None,
    value: str | None = None,
    repo_root: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Server configuration, status, and model-cell setup.

    Config actions:
    - status: Show graph path, node/edge counts, embedding backend, last updated
    - set: Update runtime setting (key + value). Keys: log_level
    - cache_clear: Wipe all embeddings from the graph

    Setup actions (host-owned model cells — no browser flow post-de-host):
    - setup_status: Show current state and which model cells have keys
    - setup_start: Explain where the host configures keys
    - setup_skip: Set local mode (local ONNX embedding, no cloud cells)
    - setup_reset: Reset state to local; host config re-resolves on next call
    - setup_complete: Re-resolve credential state from host config
    """
    match action:
        case "status":
            return _config_status(repo_root)
        case "set":
            if not key:
                return {
                    "error": "key is required for set action",
                    "valid_keys": ["log_level"],
                }
            if value is None:
                return {"error": "value is required for set action"}
            return _config_set(key, value)
        case "cache_clear":
            return _config_cache_clear(repo_root)
        case "setup_status":
            from . import credential_state as _cs
            from .credentials import configured_tasks

            # Post-de-host (BYOK cut): there is no browser setup flow and no
            # per-sub credential store. Keys are host-only material in the
            # instance config ``[models.<task>]`` cells (or ``HULL_<TASK>_API_KEY``
            # env injected at start); each key is migrated into hull's provider
            # pool on first use, so a task counts as configured when either the
            # cell or its pool carries a credential.
            _providers = configured_tasks()
            return {
                "state": "configured" if _providers else _cs.get_state().value,
                "setup_url": None,
                "providers_configured": _providers,
            }
        case "setup_start":
            from .credential_state import CredentialState, get_state

            if get_state() == CredentialState.CONFIGURED and not force:
                return {
                    "status": "already_configured",
                    "message": "Already configured. Use force=true to reconfigure.",
                }
            # Post-de-host there is no browser setup form. The host owns all
            # keys: instance ``config.toml`` ``[models.<task>]`` cells or
            # ``HULL_<TASK>_API_KEY`` env vars (spec 2026-09-26 §4).
            return {
                "status": "host_config",
                "message": (
                    "Configure keys in the instance config.toml [models.<task>] "
                    "cells (embed / rerank / chat / jev_score) or via "
                    "HULL_<TASK>_API_KEY env vars. End users never supply keys."
                ),
            }
        case "setup_skip":
            from .credential_state import CredentialState, set_state

            set_state(CredentialState.LOCAL)
            return {
                "status": "ok",
                "message": (
                    "Local mode set. Cloud cells re-resolve from host "
                    "config on the next tool call."
                ),
            }
        case "setup_reset":
            from .credential_state import CredentialState, set_state

            set_state(CredentialState.LOCAL)
            return {
                "status": "ok",
                "message": (
                    "State reset to local. Host config re-resolves on the "
                    "next tool call."
                ),
            }
        case "setup_complete":
            from .credential_state import (
                get_state as _get_state,
            )
            from .credential_state import (
                resolve_credential_state,
            )

            resolve_credential_state()
            state = _get_state()
            return {
                "status": "ok",
                "state": state.value,
                "message": "Credential state refreshed.",
            }
        case _:
            import difflib

            valid_actions = [
                "cache_clear",
                "set",
                "setup_complete",
                "setup_reset",
                "setup_skip",
                "setup_start",
                "setup_status",
                "status",
            ]
            closest = difflib.get_close_matches(action, valid_actions, n=1)
            suggestion = f" Did you mean '{closest[0]}'?" if closest else ""
            return {
                "error": f"Unknown action '{action}'.{suggestion}",
                "valid_actions": valid_actions,
            }


def _config_status(repo_root: str | None) -> dict[str, Any]:
    """Return server status."""
    from hull_core.auth.context import IdentityNotBoundError, current_user

    from .tools import _get_store

    version = _pkg_version
    embedding = describe_backend_selection()
    is_multi = current_user().mode == "multi"

    try:
        store, root = _get_store(repo_root)
        try:
            stats = store.get_stats()
            db_path = get_db_path(root)
            # Counting stored embeddings is a pure SQL op (SELECT COUNT(*)).
            # Do NOT init_backend() here: constructing the local backend loads
            # the local fastretrieval ONNX model, which can block/hang the status call
            # on Windows under stdio. Open the store without a backend; the
            # selection identity is reported separately without model construction.
            emb_store = EmbeddingStore(db_path)
            try:
                emb_count = emb_store.count()
            finally:
                emb_store.close()

            return {
                "status": "ok",
                "version": version,
                "graph_path": None if is_multi else str(db_path),
                "embedding_backend": embedding["backend"],
                "embedding_model": embedding["model"],
                "embedding_dimensions": embedding["dimensions"],
                "embedding_fallback": embedding["fallback"],
                "total_nodes": stats.total_nodes,
                "total_edges": stats.total_edges,
                "files_count": stats.files_count,
                "languages": stats.languages,
                "embeddings_count": emb_count,
                "last_updated": stats.last_updated,
            }
        finally:
            store.close()
    except IdentityNotBoundError:
        # A RuntimeError, but an unnamed caller is not "no graph yet".
        raise
    except (RuntimeError, ValueError):
        return {
            "status": "ok",
            "version": version,
            "graph_path": None,
            "embedding_backend": embedding["backend"],
            "embedding_model": embedding["model"],
            "embedding_dimensions": embedding["dimensions"],
            "embedding_fallback": embedding["fallback"],
            "total_nodes": 0,
            "total_edges": 0,
            "message": "No graph found. Run graph action=build first.",
        }


def _config_set(key: str, value: str) -> dict[str, Any]:
    """Update a runtime setting."""
    import logging

    valid_keys = {"log_level"}
    if key not in valid_keys:
        return {"error": f"Invalid key: {key}", "valid_keys": sorted(valid_keys)}

    if key == "log_level":
        level = value.upper()
        if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            return {
                "error": f"Invalid log level: {value}",
                "valid_levels": [
                    "DEBUG",
                    "INFO",
                    "WARNING",
                    "ERROR",
                    "CRITICAL",
                ],
            }
        logging.getLogger().setLevel(level)
        return {"status": "updated", "key": key, "value": level}

    return {"error": f"Unhandled key: {key}"}  # pragma: no cover


def _config_cache_clear(repo_root: str | None) -> dict[str, Any]:
    """Clear all embeddings from the graph."""
    from hull_core.auth.context import IdentityNotBoundError

    from .tools import _get_store

    try:
        store, root = _get_store(repo_root)
        try:
            db_path = get_db_path(root)
            # count() + clear() are pure SQL; no backend/model load needed
            # (avoids blocking on the local ONNX model under Windows stdio).
            emb_store = EmbeddingStore(db_path)
            try:
                count_before = emb_store.count()
                emb_store.clear()
                return {
                    "status": "cache cleared",
                    "embeddings_removed": count_before,
                }
            finally:
                emb_store.close()
        finally:
            store.close()
    except IdentityNotBoundError:
        # A RuntimeError, but an unnamed caller is not "nothing to clear".
        raise
    except (RuntimeError, ValueError):
        return {"status": "cache cleared", "embeddings_removed": 0}


# ---------------------------------------------------------------------------
# Tool 5: help (documentation)
# ---------------------------------------------------------------------------


@mcp.tool(
    description=(
        "Get full documentation for any tool. "
        "Topics: graph | query | review | config | security | recipes. "
        "Use when compressed descriptions are insufficient."
    ),
    annotations=ToolAnnotations(
        title="Help",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
def help(topic: str = "graph") -> str:
    """Load full documentation for a tool.

    Topics:
    - graph: Graph lifecycle (build, update, stats, embed)
    - query: Query operations (query, search, impact, large_functions)
    - review: Code review context generation
    - config: Server configuration (status, set, cache_clear)
    - security: Security scanning (scan, report, suppress, rule_list)
    - recipes: Common operational recipes (#319) -- workflow patterns
      that combine the core tools (freshness check, blast radius, scope
      completeness, pre-merge review, etc.)
    """
    valid_topics = {
        "graph": "graph.md",
        "query": "query.md",
        "review": "review.md",
        "config": "config.md",
        "security": "security.md",
        "recipes": "recipes.md",
    }
    filename = valid_topics.get(topic)
    if not filename:
        import difflib

        closest = difflib.get_close_matches(topic, list(valid_topics.keys()), n=1)
        suggestion = f" Did you mean '{closest[0]}'?" if closest else ""
        return _json(
            {
                "error": f"Unknown topic '{topic}'.{suggestion}",
                "valid_topics": sorted(valid_topics),
            }
        )

    try:
        doc_file = files("crg.docs").joinpath(filename)
        return doc_file.read_text()
    except (FileNotFoundError, ModuleNotFoundError):
        if topic in ("graph", "query"):
            try:
                result = get_docs_section(
                    section_name="commands", repo_root=_default_repo_root
                )
            except PermissionError:
                result = {}
            if result.get("status") == "ok":
                return result["content"]
        return _json(
            {
                "error": f"Documentation not found for topic: {topic}",
                "valid_topics": sorted(valid_topics),
            }
        )


# ---------------------------------------------------------------------------
# Tool 6: security (Phase 3 Task 5) -- scan / report / suppress / rule_list
# ---------------------------------------------------------------------------


def security(
    action: str = "scan",
    repo_root: str | None = None,
    engine: str = "heuristic",
    format: str = "json",
    rule_id: str | None = None,
    remove: bool = False,
    scope: str = "all",
    base: str = "HEAD~1",
    max_depth: int = 5,
    source: str | None = None,
    sink: str | None = None,
    limit: int = 50,
    repo: str = "",
) -> dict[str, Any]:
    """Security scanning tool: scan / report / suppress / rule_list / paths.

    Actions (required params -> optional):

    - scan (-> engine='heuristic'|'semgrep', scope='all'|'impact', base='HEAD~1', repo_root):
      Run a security scan over Function/Class/Method nodes; results are cached
      on disk and persisted to ``nodes.security_tags``.
    - paths (-> max_depth=5, source=None, sink=None, limit=50, repo='', repo_root):
      Trace call-graph taint paths from input sources to security sinks.
    - report (-> format='json'|'sarif', repo_root): Re-emit the cached scan
      payload as JSON (default) or SARIF v2.1.0.
    - suppress (rule_id -> remove=false, repo_root): Add or remove a rule_id
      from the persistent suppression list kept next to the graph DB (one
      list per namespace in ``multi`` auth mode).
    - rule_list (-> engine='heuristic'|'semgrep'): Enumerate active rules.
    """
    match action:
        case "scan":
            return security_scan(
                repo_root=repo_root, engine=engine, scope=scope, base=base
            )
        case "paths":
            return security_taint_paths(
                repo_root=repo_root,
                max_depth=max_depth,
                source=source,
                sink=sink,
                limit=limit,
                repo=repo,
            )
        case "report":
            return security_report(repo_root=repo_root, format=format)
        case "suppress":
            return security_suppress(
                repo_root=repo_root, rule_id=rule_id, remove=remove
            )
        case "rule_list":
            return security_rule_list(engine=engine)
        case _:
            import difflib

            valid_actions = ["paths", "report", "rule_list", "scan", "suppress"]
            closest = difflib.get_close_matches(action, valid_actions, n=1)
            suggestion = f" Did you mean '{closest[0]}'?" if closest else ""
            return {
                "error": f"Unknown action '{action}'.{suggestion}",
                "valid_actions": valid_actions,
            }


@mcp.tool(
    name="security",
    description=(
        "Security scanning over the code knowledge graph. "
        "Actions: scan (engine='heuristic'|'semgrep', repo_root), "
        "paths (max_depth, source, sink, limit, repo, repo_root), "
        "report (format='json'|'sarif', repo_root), "
        "suppress (rule_id, remove=false, repo_root), "
        "rule_list (engine='heuristic'|'semgrep'). "
        "Use `help` tool for full docs."
    ),
    annotations=ToolAnnotations(
        title="Security",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    task=build_task_config("optional"),
)
async def _security_mcp_tool(
    action: str = "scan",
    repo_root: str | None = None,
    engine: str = "heuristic",
    format: str = "json",
    rule_id: str | None = None,
    remove: bool = False,
    scope: str = "all",
    base: str = "HEAD~1",
    max_depth: int = 5,
    source: str | None = None,
    sink: str | None = None,
    limit: int = 50,
    repo: str = "",
) -> dict[str, Any]:
    """MCP entry point for ``security`` with optional background Tasks support."""
    return await asyncio.to_thread(
        security,
        action=action,
        repo_root=repo_root,
        engine=engine,
        format=format,
        rule_id=rule_id,
        remove=remove,
        scope=scope,
        base=base,
        max_depth=max_depth,
        source=source,
        sink=sink,
        limit=limit,
        repo=repo,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def run_http(port: int = 0, host: str | None = None) -> None:
    """Run as HTTP server with hull-core token auth.

    Post-de-host (spec 2026-09-26 §4): the serving surface is crg's FastMCP
    wrapped in hull's ``HullAuthMiddleware`` — the same composition as
    ``hull_core.server.app.build_app``, but with the crg tool set. Config
    modes (``[server] auth``): ``no-auth`` (localhost, one shared
    namespace), ``token`` (one shared token), ``multi`` (``users.toml``;
    each token maps to a namespace that scopes the graph DB at
    ``<CRG_DATA_DIR>/subs/<namespace>/graph.db``). There is no OAuth
    credential flow: keys are host-only material in
    ``[models.<task>]`` cells or ``HULL_<TASK>_API_KEY`` env.
    """
    from hull_core.auth.asgi import HullAuthMiddleware
    from hull_core.auth.middleware import Authenticator
    from hull_core.auth.users import load_users
    from hull_core.limits.limiter import SlidingWindowLimiter
    from starlette.middleware import Middleware

    from .config import ServerConfigError, load_instance_settings

    if host is None:
        host = os.environ.get("MCP_HOST") or None
    settings = load_instance_settings()
    if port == 0:
        port = int(os.environ.get("MCP_PORT", str(settings.server.port)))
    if host is None:
        host = settings.server.host

    # Security property carried over from the wp2-wip line (mirrors the cli
    # ``server start`` pre-check): an unauthenticated (no-auth) listener must
    # never bind off-loopback. Enforced here on the SHARED path so every HTTP
    # entry — ``server start``, module ``--http`` flag, ``MCP_TRANSPORT`` /
    # ``TRANSPORT_MODE`` env — fails closed, not just the CLI one.
    if (
        settings.server.auth == "no-auth"
        and host
        and host not in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ServerConfigError(
            "auth = 'no-auth' only permits loopback binds; set [server] auth "
            "to 'token' or 'multi' for a shared listener"
        )

    users_file = settings.server.users_file
    users = (
        load_users(users_file)
        if settings.server.auth == "multi" and users_file is not None
        else None
    )
    authenticator = Authenticator(settings, users=users, limiter=SlidingWindowLimiter())
    app = mcp.http_app(
        path="/mcp",
        transport="streamable-http",
        middleware=[Middleware(HullAuthMiddleware, authenticator=authenticator)],
    )

    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    await server.serve()


def serve_main(repo_root: str | None = None) -> None:
    """Run the MCP server. Defaults to stdio; opt in to HTTP via flag/env.

    Stdio mode (default): runs FastMCP stdio server directly. Reads cloud
    API keys from env vars only. Universal MCP client compatibility.

    HTTP mode (opt-in): triggered by ``--http`` argv flag,
    ``MCP_TRANSPORT=http``, or ``TRANSPORT_MODE=http``. Serves crg's tools
    behind hull-core token auth (``[server] auth``: no-auth / token /
    multi with ``users.toml``); each multi-mode namespace scopes the graph
    DB under ``CRG_DATA_DIR``.

    See the shared "stdio + pure-HTTP multi-user" design note for the
    transport-mode rationale.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--repo-root", default=None)
    parsed, _ = parser.parse_known_args(sys.argv[1:])

    if repo_root is None:
        repo_root = parsed.repo_root

    global _default_repo_root
    _default_repo_root = repo_root
    # Install the root as the default for every tool call that omits
    # ``repo_root``. The default state lives in tools.py so this wiring
    # never creates a tools -> server import cycle.
    from .tools import set_default_repo_root

    set_default_repo_root(repo_root)

    # Warm numpy's C-extension import on the MAIN thread before serving.
    #
    # The embedding backends import numpy lazily, inside a tool call. FastMCP
    # runs each sync tool in an anyio worker thread while the asyncio event loop
    # holds the GIL on the main thread. On Windows, the very first import of
    # numpy's ``_multiarray_umath`` C extension from a non-main thread in that
    # configuration deadlocks (the C-extension init waits on the main thread,
    # which is parked in the Proactor loop), so the first local-ONNX
    # ``graph embed`` would hang forever. Importing numpy here -- on the main
    # thread, before the loop starts -- makes the later worker-thread import a
    # no-op cache hit. Cheap (numpy is already a transitive dependency) and
    # backend-agnostic (both local ONNX and the cloud vector paths touch numpy).
    try:
        import numpy  # noqa: F401
    except ImportError:
        pass

    is_http = (
        parsed.http
        or "--http" in sys.argv
        or os.environ.get("MCP_TRANSPORT") == "http"
        or os.environ.get("TRANSPORT_MODE") == "http"
    )

    if is_http:
        # HTTP mode: resolve credential state eagerly at startup. Stdio mode
        # resolves lazily inside tool calls.
        from .credential_state import resolve_credential_state

        resolve_credential_state()

        asyncio.run(run_http(port=parsed.port or 0, host=parsed.host))
        return

    # Stdio mode (default): run FastMCP stdio server directly. No bridge
    # layer. Cloud API keys come from env vars only -- CRG has a local
    # fastretrieval local fallback so missing cloud creds is non-fatal.
    mcp.run(transport="stdio")


if __name__ == "__main__":
    serve_main()
