"""Build and run the evaluators used before and after training.

retrieval   Accuracy@k, MRR and NDCG on held-out questions (the headline metrics)
similarity  Pearson and Spearman correlation with the synthetic similarity scores
mse         distance between teacher and student embeddings (not a retrieval metric)
"""

from pathlib import Path
from typing import Any

from embedding_finetuning.data.schemas import QADataset, ScoredPairDataset


def build_evaluator(kind: str, path: str | Path, teacher: Any = None) -> Any:
    from sentence_transformers import evaluation

    if kind == "retrieval":
        data = QADataset.from_json(path)
        relevant = {query_id: set(docs) for query_id, docs in data.relevant_docs.items()}
        return evaluation.InformationRetrievalEvaluator(
            data.queries, data.corpus, relevant, name=kind
        )
    if kind == "similarity":
        anchors, positives, scores = ScoredPairDataset.from_json(path).columns()
        return evaluation.EmbeddingSimilarityEvaluator(anchors, positives, scores, name=kind)
    if kind == "mse":
        if teacher is None:
            raise ValueError("The mse evaluator needs a teacher (guide) model")
        anchors, positives, _ = ScoredPairDataset.from_json(path).columns()
        return evaluation.MSEEvaluator(anchors, positives, teacher_model=teacher, name=kind)
    raise ValueError(f"Unknown evaluator: {kind}")


def run_evaluators(model: Any, datasets: dict[str, str], teacher: Any = None) -> dict[str, float]:
    """Run each {evaluator: dataset path} entry and merge the metrics."""
    metrics: dict[str, float] = {}
    for kind, path in datasets.items():
        result = build_evaluator(kind, path, teacher)(model)
        metrics.update({key: float(value) for key, value in result.items()})
    return metrics
