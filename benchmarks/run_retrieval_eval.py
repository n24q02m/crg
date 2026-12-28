"""Offline $0 evaluation harness comparing BM25, 1-hop graph expansion, and RRF hybrid (#1380).

Addresses the preliminary 20-task dry-run noted in issue #1380 by generating a
deterministic, fixed-seed multi-file code graph with ``>20`` tasks (default 40)
covering ``CALLS``, ``IMPLEMENTS``, ``INHERITS``, and ``TESTED_BY`` edges plus
high-degree hub distractors. Zero network access; reproducible across machines.

Run::

    uv run python benchmarks/run_retrieval_eval.py --tasks 40 --budget 256
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

STRATEGY_NAMES = (
    "B1_bm25_file",
    "B2_bm25_symbol",
    "G1_1hop_expand",
    "H1_rrf_hybrid",
)

DEFAULT_EDGE_WEIGHTS: dict[str, float] = {
    "IMPLEMENTS": 1.0,
    "INHERITS": 0.9,
    "CALLS": 0.75,
    "TESTED_BY": 0.65,
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class EvalNode:
    node_id: str
    file_path: str
    symbol: str
    text: str
    tokens: int


@dataclass(frozen=True)
class EvalEdge:
    source: str
    target: str
    kind: str


@dataclass(frozen=True)
class EvalCorpus:
    nodes: list[EvalNode]
    edges: list[EvalEdge]


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    query: str
    gold_node_ids: frozenset[str]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def compute_line_recall(
    retrieved_ids: list[str], gold_ids: set[str] | frozenset[str]
) -> float:
    if not gold_ids or not retrieved_ids:
        return 0.0
    hits = len(set(retrieved_ids) & gold_ids)
    return hits / len(gold_ids)


def compute_block_f1(
    retrieved_ids: list[str], gold_ids: set[str] | frozenset[str]
) -> float:
    if not gold_ids or not retrieved_ids:
        return 0.0
    retrieved_set = set(retrieved_ids)
    hits = len(retrieved_set & gold_ids)
    if hits == 0:
        return 0.0
    precision = hits / len(retrieved_set)
    recall = hits / len(gold_ids)
    return (2.0 * precision * recall) / (precision + recall)


def _compute_mrr(retrieved_ids: list[str], gold_ids: frozenset[str]) -> float:
    for rank, node_id in enumerate(retrieved_ids, start=1):
        if node_id in gold_ids:
            return 1.0 / rank
    return 0.0


def _bm25_scores(
    docs: dict[str, list[str]], query_tokens: list[str]
) -> dict[str, float]:
    n_docs = len(docs)
    if n_docs == 0 or not query_tokens:
        return {}
    avgdl = sum(len(t) for t in docs.values()) / n_docs
    df: Counter[str] = Counter()
    for tokens in docs.values():
        for term in set(tokens):
            df[term] += 1
    k1 = 1.5
    b = 0.75
    scores: dict[str, float] = {}
    for doc_id, tokens in docs.items():
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avgdl, 1e-9)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scores[doc_id] = score
    return scores


def _apply_budget(
    ranked_ids: list[str], node_map: dict[str, EvalNode], token_budget: int
) -> tuple[list[str], int]:
    selected: list[str] = []
    used = 0
    for node_id in ranked_ids:
        cost = node_map[node_id].tokens
        if used + cost > token_budget:
            continue
        selected.append(node_id)
        used += cost
    return selected, used


def _paired_sign_test_pvalue(xs: list[float], ys: list[float]) -> float:
    wins = sum(1 for x, y in zip(xs, ys, strict=True) if x > y + 1e-12)
    losses = sum(1 for x, y in zip(xs, ys, strict=True) if y > x + 1e-12)
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def build_synthetic_tasks(
    num_tasks: int = 40, seed: int = 42
) -> tuple[EvalCorpus, list[EvalTask]]:
    rng = random.Random(seed)
    nodes: list[EvalNode] = []
    edges: list[EvalEdge] = []
    tasks: list[EvalTask] = []

    hub_ids: list[str] = []
    for h in range(4):
        hub_id = f"hub::logger_{h}"
        hub_ids.append(hub_id)
        nodes.append(
            EvalNode(
                node_id=hub_id,
                file_path=f"src/common/util_{h}.py",
                symbol=f"emit_metric_{h}",
                text=f"shared logger metric utility telemetry helper {h} trace audit record",
                tokens=48,
            )
        )

    for i in range(num_tasks):
        domain = f"dom{i:02d}"
        entry_id = f"{domain}::handler"
        impl_id = f"{domain}::service"
        base_id = f"{domain}::base"
        test_id = f"{domain}::test"
        distractor_id = f"{domain}::unrelated"

        entry_file = f"src/{domain}/handler.py"
        impl_file = f"src/{domain}/service.py"
        base_file = f"src/{domain}/contracts.py"
        test_file = f"tests/test_{domain}.py"

        nodes.extend(
            [
                EvalNode(
                    node_id=entry_id,
                    file_path=entry_file,
                    symbol=f"handle_{domain}_request",
                    text=f"handle {domain} request route dispatch validate payload schema",
                    tokens=56,
                ),
                EvalNode(
                    node_id=impl_id,
                    file_path=impl_file,
                    symbol=f"{domain}_executor",
                    text=f"execute workflow mutation state transition persist {domain}",
                    tokens=60,
                ),
                EvalNode(
                    node_id=base_id,
                    file_path=base_file,
                    symbol=f"ProtocolV{i % 7}",
                    text="abstract retry adapter backoff deadline base interface",
                    tokens=52,
                ),
                EvalNode(
                    node_id=test_id,
                    file_path=test_file,
                    symbol=f"verify_case_{i:02d}",
                    text="assertion regression fixture rollback scenario mock",
                    tokens=48,
                ),
                EvalNode(
                    node_id=distractor_id,
                    file_path=f"src/{domain}/format.py",
                    symbol=f"format_{domain}_banner",
                    text=f"display banner color layout padding {domain} label",
                    tokens=52,
                ),
            ]
        )

        edges.extend(
            [
                EvalEdge(entry_id, impl_id, "CALLS"),
                EvalEdge(impl_id, base_id, "IMPLEMENTS"),
                EvalEdge(impl_id, entry_id, "INHERITS"),
                EvalEdge(impl_id, test_id, "TESTED_BY"),
            ]
        )
        # Attach high-degree noisy hubs so naive 1-hop expansion pays a precision cost.
        for hub_id in rng.sample(hub_ids, k=2):
            edges.append(EvalEdge(entry_id, hub_id, "CALLS"))
            edges.append(EvalEdge(impl_id, hub_id, "CALLS"))

        query = f"fix {domain} request dispatch contract error"
        gold = frozenset({entry_id, impl_id, base_id, test_id})
        tasks.append(EvalTask(task_id=f"T{i:03d}", query=query, gold_node_ids=gold))

    return EvalCorpus(nodes=nodes, edges=edges), tasks


def run_retrieval_eval(
    num_tasks: int = 40,
    seed: int = 42,
    token_budget: int = 256,
    edge_weights: dict[str, float] | None = None,
) -> dict:
    weights = dict(DEFAULT_EDGE_WEIGHTS if edge_weights is None else edge_weights)
    corpus, tasks = build_synthetic_tasks(num_tasks=num_tasks, seed=seed)
    node_map = {n.node_id: n for n in corpus.nodes}

    sym_docs = {n.node_id: _tokenize(f"{n.symbol} {n.text}") for n in corpus.nodes}
    file_to_nodes: dict[str, list[EvalNode]] = defaultdict(list)
    for node in corpus.nodes:
        file_to_nodes[node.file_path].append(node)
    file_docs = {
        fp: _tokenize(" ".join(f"{n.symbol} {n.text}" for n in members))
        for fp, members in file_to_nodes.items()
    }

    adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for edge in corpus.edges:
        adj[edge.source].append((edge.target, edge.kind))
        adj[edge.target].append((edge.source, edge.kind))

    per_strategy: dict[str, dict[str, list[float]]] = {
        name: {"recall": [], "f1": [], "mrr": [], "tokens": []}
        for name in STRATEGY_NAMES
    }

    rrf_k = 60.0
    for task in tasks:
        q_tokens = _tokenize(task.query)
        sym_scores = _bm25_scores(sym_docs, q_tokens)
        sym_ranked = sorted(sym_scores, key=lambda nid: (-sym_scores[nid], nid))

        file_scores = _bm25_scores(file_docs, q_tokens)
        file_ranked_files = sorted(file_scores, key=lambda fp: (-file_scores[fp], fp))
        b1_ranked: list[str] = []
        for fp in file_ranked_files:
            b1_ranked.extend(n.node_id for n in file_to_nodes[fp])

        # G1: naive 1-hop expansion from top-2 BM25 seeds (unweighted neighbour flood).
        seeds = sym_ranked[:2]
        g1_candidates: list[str] = list(seeds)
        seen = set(seeds)
        for seed_id in seeds:
            for nbr, _kind in adj.get(seed_id, []):
                if nbr not in seen:
                    seen.add(nbr)
                    g1_candidates.append(nbr)

        # H1: weighted 1-hop score fused with BM25 rank via RRF.
        graph_scores: dict[str, float] = defaultdict(float)
        for rank, seed_id in enumerate(sym_ranked[:4], start=1):
            seed_weight = 1.0 / (rank + 1.0)
            for nbr, kind in adj.get(seed_id, []):
                edge_w = weights.get(kind, 0.25)
                degree_norm = 1.0 / math.sqrt(max(1, len(adj.get(nbr, []))))
                graph_scores[nbr] += seed_weight * edge_w * degree_norm

        graph_ranked = sorted(graph_scores, key=lambda nid: (-graph_scores[nid], nid))
        bm25_rank_pos = {nid: idx for idx, nid in enumerate(sym_ranked, start=1)}
        graph_rank_pos = {nid: idx for idx, nid in enumerate(graph_ranked, start=1)}
        all_candidates = sorted(
            node_map.keys(),
            key=lambda nid: (
                -(
                    (1.0 / (rrf_k + bm25_rank_pos.get(nid, len(node_map) + 1)))
                    + (1.0 / (rrf_k + graph_rank_pos.get(nid, len(node_map) + 1)))
                ),
                nid,
            ),
        )

        raw_ranked = {
            "B1_bm25_file": b1_ranked,
            "B2_bm25_symbol": sym_ranked,
            "G1_1hop_expand": g1_candidates,
            "H1_rrf_hybrid": all_candidates,
        }
        for name in STRATEGY_NAMES:
            picked, used = _apply_budget(raw_ranked[name], node_map, token_budget)
            per_strategy[name]["recall"].append(
                compute_line_recall(picked, task.gold_node_ids)
            )
            per_strategy[name]["f1"].append(
                compute_block_f1(picked, task.gold_node_ids)
            )
            per_strategy[name]["mrr"].append(_compute_mrr(picked, task.gold_node_ids))
            per_strategy[name]["tokens"].append(float(used))

    strategies_out = {}
    f1_means: dict[str, float] = {}
    for name in STRATEGY_NAMES:
        bucket = per_strategy[name]
        f1_mean = round(statistics.fmean(bucket["f1"]), 6)
        f1_means[name] = f1_mean
        strategies_out[name] = {
            "line_recall_mean": round(statistics.fmean(bucket["recall"]), 6),
            "block_f1_mean": f1_mean,
            "mrr_mean": round(statistics.fmean(bucket["mrr"]), 6),
            "avg_tokens_used": round(statistics.fmean(bucket["tokens"]), 2),
            "per_task_recall": [round(v, 4) for v in bucket["recall"]],
        }

    p_hybrid_vs_bm25 = _paired_sign_test_pvalue(
        per_strategy["H1_rrf_hybrid"]["f1"], per_strategy["B2_bm25_symbol"]["f1"]
    )
    p_hybrid_vs_1hop = _paired_sign_test_pvalue(
        per_strategy["H1_rrf_hybrid"]["f1"], per_strategy["G1_1hop_expand"]["f1"]
    )
    h1_f1 = f1_means["H1_rrf_hybrid"]
    b2_f1 = f1_means["B2_bm25_symbol"]
    g1_f1 = f1_means["G1_1hop_expand"]
    decision = (
        "ADOPT_HYBRID_RRF"
        if h1_f1 > b2_f1 and h1_f1 >= g1_f1 and p_hybrid_vs_bm25 < 0.05
        else "KEEP_BM25_DEFAULT_FLAG_GRAPH"
    )
    return {
        "num_tasks": num_tasks,
        "seed": seed,
        "token_budget": token_budget,
        "edge_weights": weights,
        "corpus_nodes": len(corpus.nodes),
        "corpus_edges": len(corpus.edges),
        "strategies": strategies_out,
        "paired_tests": {
            "H1_vs_B2_f1_sign_test_p": round(p_hybrid_vs_bm25, 6),
            "H1_vs_G1_f1_sign_test_p": round(p_hybrid_vs_1hop, 6),
        },
        "decision_summary": decision,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run offline BM25 vs 1-hop vs hybrid eval."
    )
    parser.add_argument("--tasks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_retrieval_eval(
        num_tasks=args.tasks, seed=args.seed, token_budget=args.budget
    )
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
