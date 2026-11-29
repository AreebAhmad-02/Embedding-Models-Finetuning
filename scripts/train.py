"""Fine-tune an embedding model from a YAML config.

python scripts/train.py --config configs/train/bge_small_mnrl.yaml --set training.epochs=1
"""

import argparse

from embedding_finetuning.config import load_config
from embedding_finetuning.training.trainer import train
from embedding_finetuning.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="section.key=value"
    )
    args = parser.parse_args()
    setup_logging()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
