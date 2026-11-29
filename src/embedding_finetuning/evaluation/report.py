"""Format metric comparisons between models."""

HEADLINE_METRICS = (
    "retrieval_cosine_accuracy@1",
    "retrieval_cosine_accuracy@3",
    "retrieval_cosine_accuracy@10",
    "retrieval_cosine_mrr@10",
    "retrieval_cosine_ndcg@10",
    "similarity_pearson_cosine",
    "similarity_spearman_cosine",
    "mse_negative_mse",
)


def markdown_table(results: dict[str, dict[str, float]], all_metrics: bool = False) -> str:
    """One row per metric, one column per model.

    With exactly two models, a column with the change from the first to the second is added.
    """
    if not results:
        raise ValueError("No results to report")
    names = list(results)
    available = {metric for scores in results.values() for metric in scores}
    if all_metrics:
        metrics = sorted(available)
    else:
        metrics = [m for m in HEADLINE_METRICS if m in available]
    with_change = len(names) == 2
    header = ["Metric", *names] + (["Change"] if with_change else [])
    rows = [header, ["---"] * len(header)]
    for metric in metrics:
        values = [results[name].get(metric) for name in names]
        row = [metric] + ["n/a" if v is None else f"{v:.4f}" for v in values]
        if with_change:
            row.append("n/a" if None in values else f"{values[1] - values[0]:+.4f}")
        rows.append(row)
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)
