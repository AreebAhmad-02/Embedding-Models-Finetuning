"""Turn the on-disk datasets into the columns each loss function expects."""

from pathlib import Path

from embedding_finetuning.data.schemas import QADataset, ScoredPairDataset
from embedding_finetuning.utils.io import read_json


def load_columns(path: str | Path, data_format: str, needs_score: bool) -> dict[str, list]:
    """Return training columns in the order the loss reads them.

    Sentence Transformers assigns roles by column order. A column called ``score``
    is treated as the label.
    """
    if data_format == "qa_pairs":
        if needs_score:
            raise ValueError("This loss needs similarity scores; use scored_pairs data")
        anchors, positives = QADataset.from_json(path).pairs()
        return {"anchor": anchors, "positive": positives}
    if data_format == "qa_triplets":
        if needs_score:
            raise ValueError("This loss needs similarity scores; use scored_pairs data")
        raw = read_json(path)
        columns = {name: list(raw[name]) for name in ("anchor", "positive", "negative")}
        if len({len(values) for values in columns.values()}) != 1:
            raise ValueError("anchor, positive and negative must have the same length")
        return columns
    if data_format == "scored_pairs":
        anchors, positives, scores = ScoredPairDataset.from_json(path).columns()
        columns: dict[str, list] = {"anchor": anchors, "positive": positives}
        if needs_score:
            columns["score"] = scores
        return columns
    raise ValueError(f"Unknown data format: {data_format}")
