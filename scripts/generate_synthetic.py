"""Generate synthetic questions or scored pairs from a passage corpus (needs a GPU).

python scripts/generate_synthetic.py --task qa
    --corpus outputs/data/chunks/train_corpus.json --output outputs/data/synthetic/train_qa.json
"""

import argparse

from embedding_finetuning.data.synthetic import (
    generate_qa_dataset,
    generate_scored_pair_dataset,
    load_huggingface_generator,
)
from embedding_finetuning.utils.io import read_json
from embedding_finetuning.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task", choices=("qa", "scored_pairs"), required=True)
    parser.add_argument("--corpus", required=True, help="JSON of {passage_id: text}")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="HuggingFaceH4/zephyr-7b-beta")
    parser.add_argument("--per-chunk", type=int, help="default: 2 questions or 1 pair")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--greedy", action="store_true", help="disable sampling")
    args = parser.parse_args()
    setup_logging()

    corpus = read_json(args.corpus)
    generate = load_huggingface_generator(
        args.model, load_in_4bit=not args.no_4bit, do_sample=not args.greedy
    )
    if args.task == "qa":
        dataset = generate_qa_dataset(corpus, generate, args.per_chunk or 2)
    else:
        dataset = generate_scored_pair_dataset(corpus, generate, args.per_chunk or 1)
    dataset.save_json(args.output)


if __name__ == "__main__":
    main()
