"""Two-stage retrieval: a bi-encoder finds candidates, a cross-encoder re-orders them.

The functions here use plain lists and arrays so they can be tested without any model.
"""

from collections.abc import Callable, Sequence

import numpy as np

KS = (1, 3, 5, 10)


def top_candidates(similarity: np.ndarray, doc_ids: Sequence[str], k: int) -> list[list[str]]:
    """Per query, the ids of the ``k`` most similar documents, best first."""
    order = np.argsort(-similarity, axis=1)[:, :k]
    return [[doc_ids[i] for i in row] for row in order]


def rerank(
    queries: Sequence[str],
    candidates: Sequence[Sequence[str]],
    corpus: dict[str, str],
    score_pairs: Callable[[list[tuple[str, str]]], Sequence[float]],
) -> list[list[str]]:
    """Re-order each query's candidates by ``score_pairs`` (higher is more relevant)."""
    pairs = [(q, corpus[d]) for q, docs in zip(queries, candidates, strict=True) for d in docs]
    scores = list(score_pairs(pairs))
    if len(scores) != len(pairs):
        raise ValueError("score_pairs must return one score per (query, passage) pair")
    reranked, start = [], 0
    for docs in candidates:
        chunk = scores[start : start + len(docs)]
        start += len(docs)
        order = sorted(range(len(docs)), key=lambda i: -chunk[i])
        reranked.append([docs[i] for i in order])
    return reranked


def retrieval_metrics(
    rankings: Sequence[Sequence[str]], relevant: Sequence[set[str]], ks: Sequence[int] = KS
) -> dict[str, float]:
    """Accuracy@k for each k, plus MRR@10, over ranked document ids."""
    if len(rankings) != len(relevant):
        raise ValueError("rankings and relevant must have the same length")
    metrics = {f"accuracy@{k}": 0.0 for k in ks}
    metrics["mrr@10"] = 0.0
    for ranked, rel in zip(rankings, relevant, strict=True):
        first = next((i for i, d in enumerate(ranked) if d in rel), None)
        if first is None:
            continue
        for k in ks:
            metrics[f"accuracy@{k}"] += first < k
        if first < 10:
            metrics["mrr@10"] += 1.0 / (first + 1)
    n = max(len(rankings), 1)
    return {name: value / n for name, value in metrics.items()}


def wrong_at_1(
    queries: Sequence[str],
    rankings: Sequence[Sequence[str]],
    relevant: Sequence[set[str]],
    corpus: dict[str, str],
    snippet: int = 300,
) -> list[dict]:
    """Questions whose first result is not a relevant passage, for manual inspection."""
    rows = []
    for query, ranked, rel in zip(queries, rankings, relevant, strict=True):
        if ranked and ranked[0] in rel:
            continue
        rank = next((i + 1 for i, d in enumerate(ranked) if d in rel), None)
        correct = sorted(rel)[0]
        rows.append(
            {
                "question": query,
                "rank_of_correct_passage": rank,
                "correct_passage": corpus[correct][:snippet],
                "top_result": corpus[ranked[0]][:snippet] if ranked else "",
            }
        )
    return rows
