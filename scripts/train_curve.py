"""Train while recording training-set and held-out scores after every epoch.

python scripts/train_curve.py --config configs/train/bge_small_mnrl_curve.yaml \
    --stop-at-train-accuracy 0.80

Without --stop-at-train-accuracy the run goes through every epoch and prints the full curve.
"""

import argparse
from pathlib import Path

from embedding_finetuning.config import load_config
from embedding_finetuning.training.curve import format_curve, make_callback
from embedding_finetuning.training.trainer import train
from embedding_finetuning.utils.logging import setup_logging

TRAIN_EVAL_DATA = "data/synthetic/qa_pairs/trained_synthetic_qa_dataset.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="section.key=value"
    )
    parser.add_argument("--train-eval-data", default=TRAIN_EVAL_DATA)
    parser.add_argument("--every", type=int, default=1, help="evaluate every N epochs")
    parser.add_argument(
        "--stop-at-train-accuracy",
        type=float,
        help="stop at the first epoch whose training Accuracy@1 reaches this (e.g. 0.80)",
    )
    args = parser.parse_args()
    setup_logging()

    config = load_config(args.config, args.overrides)
    callback = make_callback(
        args.train_eval_data,
        config.data.eval["retrieval"],
        config.run_dir,
        every=args.every,
        stop_at_train_accuracy=args.stop_at_train_accuracy,
    )
    train(config, callbacks=[callback])
    table = format_curve(callback.history)
    (Path(config.run_dir) / "curve.md").write_text(table + "\n", encoding="utf-8")
    print("\nTraining-set and held-out scores after each epoch:\n")
    print(table)


if __name__ == "__main__":
    main()
