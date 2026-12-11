"""Config-driven fine-tuning: baseline evaluation, training, final evaluation, artifacts."""

import logging
import math

from embedding_finetuning.config import Config
from embedding_finetuning.data.loaders import load_columns
from embedding_finetuning.evaluation.evaluators import run_evaluators
from embedding_finetuning.evaluation.report import markdown_table
from embedding_finetuning.models.losses import build_loss, get_loss_spec
from embedding_finetuning.utils.io import write_json

logger = logging.getLogger(__name__)


def warmup_steps(num_examples: int, batch_size: int, epochs: int, ratio: float) -> int:
    return int(math.ceil(num_examples / batch_size) * epochs * ratio)


def train(config: Config, callbacks: list | None = None) -> dict[str, dict[str, float]]:
    """Run one experiment and return {"baseline": metrics, "finetuned": metrics}.

    The final model is the one from the last step. No checkpoint is selected using the
    evaluation set, so the reported metrics are not tuned on it.
    """
    import torch
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.training_args import BatchSamplers
    from transformers import set_seed

    spec = get_loss_spec(config.loss.name)
    # Validate the data before downloading any model.
    columns = load_columns(config.data.train_path, config.data.train_format, spec.needs_score)
    train_dataset = Dataset.from_dict(columns)

    set_seed(config.training.seed)
    model = SentenceTransformer(config.model.name)
    if config.model.max_seq_length:
        model.max_seq_length = config.model.max_seq_length
    guide = SentenceTransformer(config.model.guide_name) if config.model.guide_name else None

    run_dir = config.run_dir
    write_json(config.to_dict(), run_dir / "config.json")

    results = {"baseline": run_evaluators(model, config.data.eval, teacher=guide)}
    write_json(results["baseline"], run_dir / "metrics_baseline.json")

    settings = config.training
    use_cuda = torch.cuda.is_available()
    if (settings.fp16 or settings.bf16) and not use_cuda:
        logger.warning("No CUDA GPU found; training in full precision")

    args = SentenceTransformerTrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        weight_decay=settings.weight_decay,
        warmup_steps=warmup_steps(
            len(train_dataset), settings.batch_size, settings.epochs, settings.warmup_ratio
        ),
        fp16=settings.fp16 and use_cuda,
        bf16=settings.bf16 and use_cuda,
        batch_sampler=BatchSamplers(settings.batch_sampler),
        seed=settings.seed,
        logging_steps=settings.logging_steps,
        save_strategy="no",
        report_to="none",
    )
    loss = build_loss(config.loss.name, model, guide=guide, params=config.loss.params)
    SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_dataset, loss=loss, callbacks=callbacks
    ).train()

    final_dir = run_dir / "model"
    model.save_pretrained(str(final_dir))

    results["finetuned"] = run_evaluators(model, config.data.eval, teacher=guide)
    write_json(results["finetuned"], run_dir / "metrics_finetuned.json")
    report = markdown_table(results)
    (run_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    logger.info("Model saved to %s\n%s", final_dir, report)

    if config.hub.repo_id:
        model.push_to_hub(config.hub.repo_id, private=config.hub.private)
    return results
