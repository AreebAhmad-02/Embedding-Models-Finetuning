"""Mine hard negatives: wrong passages that the model finds almost as similar as the right one.

Training with these teaches the model to separate near-duplicate passages, which is what
limits Accuracy@1 on legal and tax text. Only the training corpus is used.
"""

import random
from collections.abc import Sequence

import numpy as np

from embedding_finetuning.data.schemas import QADataset


def pick_negatives(
    question_vectors: np.ndarray,
    passage_vectors: np.ndarray,
    relevant: Sequence[set[int]],
    *,
    pool: int = 5,
    max_ratio: float = 0.95,
    seed: int = 42,
) -> list[int]:
    """Return one negative passage index per question.

    Candidates are passages that are not relevant to the question and score at most
    ``max_ratio`` of the best relevant passage's similarity. Passages scoring higher may well
    answer the question too (a false negative), so they are skipped. One of the ``pool``
    highest-scoring candidates is chosen at random. A question with no candidate gets a random
    non-relevant passage.
    """
    q = question_vectors / np.linalg.norm(question_vectors, axis=1, keepdims=True)
    p = passage_vectors / np.linalg.norm(passage_vectors, axis=1, keepdims=True)
    sims = q @ p.T
    rng = random.Random(seed)
    chosen: list[int] = []
    for row, rel in zip(sims, relevant, strict=True):
        if not rel:
            raise ValueError("Every question needs at least one relevant passage")
        ceiling = max(row[i] for i in rel)
        ceiling = ceiling * max_ratio if ceiling > 0 else ceiling
        order = [int(i) for i in np.argsort(-row) if int(i) not in rel]
        if not order:
            raise ValueError("Every passage is relevant to a question; no negative exists")
        candidates = [i for i in order if row[i] <= ceiling][:pool]
        chosen.append(rng.choice(candidates) if candidates else rng.choice(order))
    return chosen


def build_triplets(
    dataset: QADataset,
    question_vectors: np.ndarray,
    passage_vectors: np.ndarray,
    **options,
) -> dict[str, list[str]]:
    """Columns ``anchor``, ``positive`` and ``negative`` in the order of ``dataset.queries``.

    The vectors must be in the order of ``dataset.queries`` and ``dataset.corpus``.
    """
    passage_ids = list(dataset.corpus)
    position = {doc_id: i for i, doc_id in enumerate(passage_ids)}
    query_ids = list(dataset.queries)
    relevant = [{position[d] for d in dataset.relevant_docs[q]} for q in query_ids]
    negatives = pick_negatives(question_vectors, passage_vectors, relevant, **options)
    return {
        "anchor": [dataset.queries[q] for q in query_ids],
        "positive": [dataset.corpus[dataset.relevant_docs[q][0]] for q in query_ids],
        "negative": [dataset.corpus[passage_ids[i]] for i in negatives],
    }
