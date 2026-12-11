"""Record training-set and held-out retrieval scores after each epoch.

Training-set scores are a diagnostic only: they show how much of the training data the model
has fitted. The held-out scores are the ones that measure quality. Reading the two together
shows where more training stops helping.
"""

import logging
from pathlib import Path

from embedding_finetuning.evaluation.evaluators import run_evaluators
from embedding_finetuning.utils.io import write_json

logger = logging.getLogger(__name__)

COLUMNS = (
    ("train acc@1", "train", "retrieval_cosine_accuracy@1", "{:.1%}"),
    ("train acc@10", "train", "retrieval_cosine_accuracy@10", "{:.1%}"),
    ("held-out acc@1", "heldout", "retrieval_cosine_accuracy@1", "{:.1%}"),
    ("held-out acc@3", "heldout", "retrieval_cosine_accuracy@3", "{:.1%}"),
    ("held-out acc@10", "heldout", "retrieval_cosine_accuracy@10", "{:.1%}"),
    ("held-out MRR@10", "heldout", "retrieval_cosine_mrr@10", "{:.3f}"),
)


def format_curve(history: list[dict]) -> str:
    """Markdown table with one row per recorded epoch."""
    header = "| epoch | " + " | ".join(name for name, *_ in COLUMNS) + " |"
    lines = [header, "|---|" + "---|" * len(COLUMNS)]
    for row in history:
        cells = [fmt.format(row[split][key]) for _, split, key, fmt in COLUMNS]
        lines.append(f"| {row['epoch']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_callback(
    train_path: str,
    heldout_path: str,
    output_dir: str | Path,
    every: int = 1,
    stop_at_train_accuracy: float | None = None,
):
    """Build a trainer callback. Stops training once training Accuracy@1 reaches the target."""
    from transformers import TrainerCallback

    class AccuracyCurve(TrainerCallback):
        def __init__(self) -> None:
            self.history: list[dict] = []

        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            epoch = int(round(state.epoch))
            if epoch % every:
                return control
            row = {
                "epoch": epoch,
                "train": run_evaluators(model, {"retrieval": train_path}),
                "heldout": run_evaluators(model, {"retrieval": heldout_path}),
            }
            self.history.append(row)
            write_json(self.history, Path(output_dir) / "curve.json")
            logger.info("epoch %d\n%s", epoch, format_curve(self.history[-1:]))
            reached = row["train"]["retrieval_cosine_accuracy@1"]
            if stop_at_train_accuracy is not None and reached >= stop_at_train_accuracy:
                logger.info(
                    "Training accuracy@1 %.1f%% reached the target; stopping", reached * 100
                )
                control.should_training_stop = True
            return control

    return AccuracyCurve()
