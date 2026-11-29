from pathlib import Path

import pytest

from embedding_finetuning.data.chunking import split_corpus
from embedding_finetuning.data.ocr import first_page, parse_gcs_uri, response_text
from embedding_finetuning.data.preprocess import clean_file, remove_number_lines
from embedding_finetuning.data.schemas import QADataset, ScoredPairDataset
from embedding_finetuning.data.synthetic import (
    generate_qa_dataset,
    generate_scored_pair_dataset,
    parse_questions,
    parse_scored_pairs,
)

ROOT = Path(__file__).parent.parent
PROCESSED = ROOT / "data" / "processed"


def test_remove_number_lines():
    lines = ["1\n", "Section 2\n", "23\n", "0.5% rate\n", "42"]
    assert remove_number_lines(lines) == ["Section 2\n", "0.5% rate\n"]


@pytest.mark.parametrize("batch", ["batch1", "batch2"])
def test_cleaning_reproduces_committed_files(batch, tmp_path):
    clean_file(PROCESSED / f"{batch}.txt", tmp_path / "out.txt")
    expected = (PROCESSED / f"{batch}preprocessed_file.txt").read_text(encoding="utf-8")
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == expected


def test_qa_eval_passages_are_not_in_training():
    folder = ROOT / "data" / "synthetic" / "qa_pairs"
    train = QADataset.from_json(folder / "trained_synthetic_qa_dataset.json")
    held_out = QADataset.from_json(folder / "eval_synthetic_qa_dataset.json")
    assert not set(train.corpus.values()) & set(held_out.corpus.values())


def test_schema_validation():
    with pytest.raises(ValueError):
        QADataset(queries={"q": "?"}, corpus={}, relevant_docs={"q": ["missing"]})
    with pytest.raises(ValueError):
        ScoredPairDataset(anchors={"a": "x"}, positives={"a": "y"}, similarities={"a": 1.5})


def test_split_corpus():
    corpus = {str(i): f"passage {i}" for i in range(10)}
    train, held_out = split_corpus(corpus, 0.2, seed=1)
    assert len(held_out) == 2 and not train.keys() & held_out.keys()
    assert train | held_out == corpus
    assert split_corpus(corpus, 0.2, seed=1) == (train, held_out)


def test_parse_llm_output():
    assert parse_questions("1. First?\n\n2) Second?\n3. Third?", 2) == ["First?", "Second?"]
    response = (
        "Anchor: A one | Positive: B one | Similarity-Score: 0.9\n"
        "Anchor: bad | Positive: score | Similarity-Score: 7\n"
        "Anchor: A two\n\nPositive: B two\n\nSimilarity-Score: 1."
    )
    assert parse_scored_pairs(response) == [("A one", "B one", 0.9), ("A two", "B two", 1.0)]


def test_generation_with_fake_llm():
    corpus = {"p1": "text"}
    qa = generate_qa_dataset(corpus, lambda _: "1. What?\n2. Why?")
    assert qa.pairs() == (["What?", "Why?"], ["text", "text"])
    pairs = generate_scored_pair_dataset(
        corpus, lambda _: "Anchor: a | Positive: b | Similarity-Score: 0.5"
    )
    assert pairs.columns() == (["a"], ["b"], [0.5])
    assert list(pairs.anchor_contexts.values()) == ["p1"]


def test_ocr_helpers():
    assert parse_gcs_uri("gs://bucket/a/b/") == ("bucket", "a/b/")
    with pytest.raises(ValueError):
        parse_gcs_uri("s3://bucket/a")
    names = ["x/output-1001-to-1100.json", "x/output-201-to-300.json"]
    assert sorted(names, key=first_page) == names[::-1]
    assert response_text({"responses": [{"fullTextAnnotation": {"text": "a"}}, {}]}) == "a"
