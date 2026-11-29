"""Evaluate one or more models on held-out data.

python scripts/evaluate.py --model BAAI/bge-small-en --model outputs/bge_small_mnrl/model
"""

import argparse

from embedding_finetuning.evaluation.evaluators import run_evaluators
from embedding_finetuning.evaluation.report import markdown_table
from embedding_finetuning.utils.io import write_json
from embedding_finetuning.utils.logging import setup_logging

RETRIEVAL_DATA = "data/synthetic/qa_pairs/eval_synthetic_qa_dataset.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", action="append", required=True, help="Hub id or local path")
    parser.add_argument("--retrieval-data", default=RETRIEVAL_DATA)
    parser.add_argument("--similarity-data", help="scored-pair JSON for correlation metrics")
    parser.add_argument("--all-metrics", action="store_true")
    parser.add_argument("--output", help="write all metrics to this JSON file")
    args = parser.parse_args()
    setup_logging()

    from sentence_transformers import SentenceTransformer

    datasets = {"retrieval": args.retrieval_data}
    if args.similarity_data:
        datasets["similarity"] = args.similarity_data
    results = {name: run_evaluators(SentenceTransformer(name), datasets) for name in args.model}
    print(markdown_table(results, all_metrics=args.all_metrics))
    if args.output:
        write_json(results, args.output)


if __name__ == "__main__":
    main()
