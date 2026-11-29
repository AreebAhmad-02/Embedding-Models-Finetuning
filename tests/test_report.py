import pytest

from embedding_finetuning.evaluation.report import markdown_table
from embedding_finetuning.training.trainer import warmup_steps


def test_table_with_change():
    metric = "retrieval_cosine_accuracy@1"
    table = markdown_table({"before": {metric: 0.5}, "after": {metric: 0.625}})
    assert f"| {metric} | 0.5000 | 0.6250 | +0.1250 |" in table


def test_empty_results():
    with pytest.raises(ValueError):
        markdown_table({})


def test_warmup_steps_counts_partial_batches():
    assert warmup_steps(238, 10, 10, 1.0) == 240
