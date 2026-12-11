from embedding_finetuning.training.curve import format_curve


def _row(epoch, train1, held1):
    keys = {
        "retrieval_cosine_accuracy@1": 0,
        "retrieval_cosine_accuracy@3": 0.8,
        "retrieval_cosine_accuracy@10": 0.9,
        "retrieval_cosine_mrr@10": 0.7,
    }
    return {
        "epoch": epoch,
        "train": {**keys, "retrieval_cosine_accuracy@1": train1},
        "heldout": {**keys, "retrieval_cosine_accuracy@1": held1},
    }


def test_format_curve_has_one_row_per_epoch():
    table = format_curve([_row(1, 0.5, 0.6), _row(2, 0.8, 0.62)])
    lines = table.splitlines()
    assert len(lines) == 4
    assert lines[2].startswith("| 1 | 50.0% |") and "62.0%" in lines[3]
