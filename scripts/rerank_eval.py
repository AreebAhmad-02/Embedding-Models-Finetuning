"""Re-rank a bi-encoder's top results with a cross-encoder and measure the effect.

python scripts/rerank_eval.py --model Areeb-02/bge-small-en-MultiplrRankingLoss-Tax-dataset \
    --reranker BAAI/bge-reranker-base --reranker BAAI/bge-reranker-large

The cross-encoders are used as published, with no training on this data. Pass the
held-out file to report held-out scores.
"""

import argparse

from embedding_finetuning.data.schemas import QADataset
from embedding_finetuning.evaluation.rerank import (
    rerank,
    retrieval_metrics,
    top_candidates,
    wrong_at_1,
)
from embedding_finetuning.utils.io import write_json
from embedding_finetuning.utils.logging import setup_logging

EVAL_DATA = "data/synthetic/qa_pairs/eval_synthetic_qa_dataset.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="bi-encoder (Hub id or local path)")
    parser.add_argument("--reranker", action="append", required=True, help="cross-encoder id")
    parser.add_argument("--data", default=EVAL_DATA)
    parser.add_argument("--top-k", type=int, default=10, help="candidates passed to the reranker")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--errors-output", help="write the questions answered wrongly at rank 1")
    parser.add_argument("--output", help="write all metrics to this JSON file")
    args = parser.parse_args()
    setup_logging()

    from sentence_transformers import CrossEncoder, SentenceTransformer

    data = QADataset.from_json(args.data)
    query_ids, doc_ids = list(data.queries), list(data.corpus)
    queries = [data.queries[q] for q in query_ids]
    relevant = [set(data.relevant_docs[q]) for q in query_ids]

    bi_encoder = SentenceTransformer(args.model)
    q_vectors = bi_encoder.encode(queries, normalize_embeddings=True)
    d_vectors = bi_encoder.encode([data.corpus[d] for d in doc_ids], normalize_embeddings=True)
    candidates = top_candidates(q_vectors @ d_vectors.T, doc_ids, args.top_k)

    results = {"bi-encoder only": retrieval_metrics(candidates, relevant)}
    rankings = {"bi-encoder only": candidates}
    for name in args.reranker:
        cross = CrossEncoder(name, max_length=args.max_length)
        rankings[name] = rerank(
            queries,
            candidates,
            data.corpus,
            lambda pairs, model=cross: model.predict(
                [list(pair) for pair in pairs], batch_size=16, show_progress_bar=True
            ),
        )
        results[name] = retrieval_metrics(rankings[name], relevant)

    names = list(results)
    print("| Metric | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for metric in results[names[0]]:
        cells = " | ".join(f"{results[n][metric]:.4f}" for n in names)
        print(f"| {metric} | {cells} |")

    if args.output:
        write_json(results, args.output)
    if args.errors_output:
        best = max(results, key=lambda n: results[n]["accuracy@1"])
        rows = wrong_at_1(queries, rankings[best], relevant, data.corpus)
        write_json({"ranking": best, "wrong_at_rank_1": rows}, args.errors_output)
        print(f"\n{len(rows)} questions wrong at rank 1 ({best}) written to {args.errors_output}")


if __name__ == "__main__":
    main()
