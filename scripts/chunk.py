"""Chunk cleaned documents into train and evaluation passage sets.

python scripts/chunk.py --config configs/data/chunking.yaml
"""

import argparse
from pathlib import Path

import yaml

from embedding_finetuning.data.chunking import chunk_files, split_corpus
from embedding_finetuning.utils.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/data/chunking.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    sizes = {key: config[key] for key in ("chunk_size", "chunk_overlap")}
    if config.get("eval_files"):  # hold out whole documents
        train = chunk_files(config["train_files"], **sizes)
        held_out = chunk_files(config["eval_files"], **sizes)
    else:  # random passage-level split
        corpus = chunk_files(config["train_files"], **sizes)
        train, held_out = split_corpus(corpus, config["eval_fraction"], config["seed"])

    output_dir = Path(config["output_dir"])
    write_json(train, output_dir / "train_corpus.json")
    write_json(held_out, output_dir / "eval_corpus.json")
    print(f"{len(train)} train and {len(held_out)} eval passages written to {output_dir}")


if __name__ == "__main__":
    main()
