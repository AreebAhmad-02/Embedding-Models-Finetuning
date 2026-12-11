import numpy as np
import pytest

from embedding_finetuning.evaluation.rerank import (
    rerank,
    retrieval_metrics,
    top_candidates,
    wrong_at_1,
)


def test_top_candidates_orders_by_similarity():
    sim = np.array([[0.1, 0.9, 0.5], [0.7, 0.2, 0.3]])
    assert top_candidates(sim, ["a", "b", "c"], 2) == [["b", "c"], ["a", "c"]]


def test_rerank_reorders_each_query_by_score():
    corpus = {"a": "pa", "b": "pb", "c": "pc"}
    candidates = [["a", "b", "c"], ["c", "a"]]
    # Scores favour passage "c" for the first query and "a" for the second.
    score = {("q1", "pc"): 9, ("q1", "pa"): 5, ("q1", "pb"): 1, ("q2", "pa"): 7, ("q2", "pc"): 2}
    out = rerank(["q1", "q2"], candidates, corpus, lambda pairs: [score[p] for p in pairs])
    assert out == [["c", "a", "b"], ["a", "c"]]
    with pytest.raises(ValueError):
        rerank(["q1"], [["a"]], corpus, lambda pairs: [])


def test_retrieval_metrics():
    rankings = [["a", "b", "c"], ["x", "y", "b"], ["x", "y", "z"]]
    relevant = [{"a"}, {"b"}, {"q"}]
    m = retrieval_metrics(rankings, relevant)
    assert m["accuracy@1"] == pytest.approx(1 / 3)
    assert m["accuracy@3"] == pytest.approx(2 / 3)
    assert m["mrr@10"] == pytest.approx((1 + 1 / 3 + 0) / 3)


def test_wrong_at_1_reports_rank_and_text():
    corpus = {"a": "right passage", "b": "wrong passage"}
    rows = wrong_at_1(["q?"], [["b", "a"]], [{"a"}], corpus)
    assert rows == [
        {
            "question": "q?",
            "rank_of_correct_passage": 2,
            "correct_passage": "right passage",
            "top_result": "wrong passage",
        }
    ]
    assert wrong_at_1(["q?"], [["a", "b"]], [{"a"}], corpus) == []
