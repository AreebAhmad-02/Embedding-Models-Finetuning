"""Turn the on-disk datasets into the columns each loss function expects."""

from pathlib import Path

from embedding_finetuning.data.schemas import QADataset, ScoredPairDataset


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
    if data_format == "scored_pairs":
        anchors, positives, scores = ScoredPairDataset.from_json(path).columns()
        columns: dict[str, list] = {"anchor": anchors, "positive": positives}
        if needs_score:
            columns["score"] = scores
        return columns
    raise ValueError(f"Unknown data format: {data_format}")
