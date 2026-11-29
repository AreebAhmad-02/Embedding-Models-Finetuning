"""On-disk dataset formats.

The JSON layout matches the files produced by the original notebooks.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

from embedding_finetuning.utils.io import read_json, write_json


@dataclass
class QADataset:
    """Synthetic questions, each linked to the passage that answers it."""

    queries: dict[str, str]
    corpus: dict[str, str]
    relevant_docs: dict[str, list[str]]
    mode: str = "text"

    def __post_init__(self) -> None:
        for query_id in self.queries:
            doc_ids = self.relevant_docs.get(query_id)
            if not doc_ids:
                raise ValueError(f"Query {query_id} has no relevant document")
            missing = [d for d in doc_ids if d not in self.corpus]
            if missing:
                raise ValueError(f"Query {query_id} points to unknown documents {missing}")

    def pairs(self) -> tuple[list[str], list[str]]:
        """Aligned (question, first relevant passage) lists."""
        questions = list(self.queries.values())
        passages = [self.corpus[self.relevant_docs[q][0]] for q in self.queries]
        return questions, passages

    @classmethod
    def from_json(cls, path: str | Path) -> "QADataset":
        return cls(**read_json(path))

    def save_json(self, path: str | Path) -> None:
        write_json(asdict(self), path)


@dataclass
class ScoredPairDataset:
    """Anchor and positive statements with a similarity score in [0, 1]."""

    anchors: dict[str, str]
    positives: dict[str, str]
    similarities: dict[str, float]
    corpus: dict[str, str] = field(default_factory=dict)
    anchor_contexts: dict[str, str] = field(default_factory=dict)  # pair id -> passage id
    mode: str = "text"

    def __post_init__(self) -> None:
        if not self.anchors.keys() == self.positives.keys() == self.similarities.keys():
            raise ValueError("anchors, positives and similarities must share the same ids")
        bad = {k: v for k, v in self.similarities.items() if not 0.0 <= v <= 1.0}
        if bad:
            raise ValueError(f"Similarity scores outside [0, 1]: {bad}")

    def columns(self) -> tuple[list[str], list[str], list[float]]:
        ids = list(self.anchors)
        return (
            [self.anchors[i] for i in ids],
            [self.positives[i] for i in ids],
            [float(self.similarities[i]) for i in ids],
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ScoredPairDataset":
        return cls(**read_json(path))

    def save_json(self, path: str | Path) -> None:
        write_json(asdict(self), path)
