import numpy as np
import pytest

from embedding_finetuning.config import load_config
from embedding_finetuning.data.hard_negatives import build_triplets, pick_negatives
from embedding_finetuning.data.loaders import load_columns
from embedding_finetuning.data.schemas import QADataset
from embedding_finetuning.utils.io import write_json

PASSAGES = np.array([[1.0, 0.0], [0.9, 0.44], [0.0, 1.0], [-1.0, 0.0]])


def test_negative_is_never_relevant_and_skips_likely_false_negatives():
    questions = np.array([[1.0, 0.0]])
    # Passage 1 is almost as close as the right passage 0, so it is skipped as a possible
    # false negative; passage 2 is the closest remaining candidate.
    picked = pick_negatives(questions, PASSAGES, [{0}], pool=1, max_ratio=0.85)
    assert picked == [2]


def test_negative_falls_back_when_no_candidate_qualifies():
    picked = pick_negatives(np.array([[1.0, 0.0]]), PASSAGES, [{0}], pool=1, max_ratio=-5.0)
    assert picked[0] in {1, 2, 3}


def test_pick_is_deterministic_and_validates_input():
    q = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert pick_negatives(q, PASSAGES, [{0}, {2}], seed=3) == pick_negatives(
        q, PASSAGES, [{0}, {2}], seed=3
    )
    with pytest.raises(ValueError):
        pick_negatives(q, PASSAGES, [set(), {2}])


def test_build_triplets_and_loader(tmp_path):
    dataset = QADataset(
        queries={"q1": "first?", "q2": "second?"},
        corpus={"a": "pa", "b": "pb", "c": "pc"},
        relevant_docs={"q1": ["a"], "q2": ["b"]},
    )
    passages = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    questions = np.array([[1.0, 0.0], [0.0, 1.0]])
    triplets = build_triplets(dataset, questions, passages)
    assert triplets["anchor"] == ["first?", "second?"]
    assert triplets["positive"] == ["pa", "pb"]
    assert triplets["negative"][0] != "pa" and triplets["negative"][1] != "pb"

    path = tmp_path / "triplets.json"
    write_json(triplets, path)
    assert load_columns(path, "qa_triplets", needs_score=False) == triplets
    with pytest.raises(ValueError):
        load_columns(path, "qa_triplets", needs_score=True)


def test_new_configs_load():
    for name in ("bge_small_mnrl_v2", "bge_small_mnrl_hardneg"):
        config = load_config(f"configs/train/{name}.yaml")
        assert config.training.batch_sampler == "no_duplicates"
    with pytest.raises(ValueError):
        load_config("configs/train/bge_small_mnrl_v2.yaml", ["training.batch_sampler=oops"])
