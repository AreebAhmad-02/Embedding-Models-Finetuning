"""Build (question, passage, hard negative) training triplets from the training questions.

python scripts/mine_hard_negatives.py --model BAAI/bge-small-en
"""

import argparse

from embedding_finetuning.data.hard_negatives import build_triplets
from embedding_finetuning.data.schemas import QADataset
from embedding_finetuning.utils.io import write_json
from embedding_finetuning.utils.logging import setup_logging

TRAIN_DATA = "data/synthetic/qa_pairs/trained_synthetic_qa_dataset.json"
OUTPUT = "outputs/data/hard_negatives/train_triplets.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="BAAI/bge-small-en", help="model used to find negatives")
    parser.add_argument("--train-data", default=TRAIN_DATA)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--pool", type=int, default=5, help="choose among this many top candidates")
    parser.add_argument("--max-ratio", type=float, default=0.95, help="skip likely false negatives")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    setup_logging()

    from sentence_transformers import SentenceTransformer

    dataset = QADataset.from_json(args.train_data)
    model = SentenceTransformer(args.model)
    questions = model.encode(list(dataset.queries.values()), show_progress_bar=True)
    passages = model.encode(list(dataset.corpus.values()), show_progress_bar=True)
    triplets = build_triplets(
        dataset, questions, passages, pool=args.pool, max_ratio=args.max_ratio, seed=args.seed
    )
    write_json(triplets, args.output)
    print(f"Wrote {len(triplets['anchor'])} triplets to {args.output}")


if __name__ == "__main__":
    main()
