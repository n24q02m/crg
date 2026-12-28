"""Fail-first tests for offline BM25 vs 1-hop vs hybrid retrieval eval (#1380)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.run_retrieval_eval import (  # noqa: E402
    DEFAULT_EDGE_WEIGHTS,
    STRATEGY_NAMES,
    build_synthetic_tasks,
    compute_block_f1,
    compute_line_recall,
    run_retrieval_eval,
)


def test_synthetic_corpus_exceeds_20_tasks_for_confirmatory_eval() -> None:
    corpus, tasks = build_synthetic_tasks(num_tasks=40, seed=42)
    assert len(corpus.nodes) >= 80
    assert len(corpus.edges) >= 80
    assert len(tasks) == 40
    for task in tasks:
        assert task.query
        assert task.gold_node_ids


def test_line_recall_and_block_f1_exact_values() -> None:
    assert compute_line_recall(["a", "b"], {"a", "b", "c", "d"}) == 0.5
    assert compute_line_recall([], {"a"}) == 0.0
    assert compute_line_recall(["a"], set()) == 0.0
    assert round(compute_block_f1(["a", "b", "x"], {"a", "b", "c"}), 6) == round(
        2 * (2 / 3) * (2 / 3) / ((2 / 3) + (2 / 3)), 6
    )
    assert compute_block_f1([], {"a"}) == 0.0


def test_run_retrieval_eval_compares_all_four_strategies_and_respects_budget() -> None:
    report = run_retrieval_eval(num_tasks=40, seed=42, token_budget=256)
    assert report["num_tasks"] == 40
    assert report["token_budget"] == 256
    assert report["edge_weights"] == DEFAULT_EDGE_WEIGHTS
    assert list(report["strategies"].keys()) == list(STRATEGY_NAMES)
    for name, metrics in report["strategies"].items():
        assert 0.0 <= metrics["line_recall_mean"] <= 1.0, name
        assert 0.0 <= metrics["block_f1_mean"] <= 1.0, name
        assert 0.0 <= metrics["mrr_mean"] <= 1.0, name
        assert metrics["avg_tokens_used"] <= 256.0, name
        assert len(metrics["per_task_recall"]) == 40
    assert "decision_summary" in report
    assert "paired_tests" in report
    # Hybrid rank fusion should be at least as strong as naive 1-hop on F1
    # because it filters noisy 1-hop neighbours with BM25 rank fusion + edge weights.
    assert (
        report["strategies"]["H1_rrf_hybrid"]["block_f1_mean"]
        >= report["strategies"]["G1_1hop_expand"]["block_f1_mean"]
    )
