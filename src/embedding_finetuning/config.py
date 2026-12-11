"""Typed training configuration loaded from YAML.

Unknown keys are rejected so that a typo fails loudly instead of silently using a default.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DATA_FORMATS = ("qa_pairs", "qa_triplets", "scored_pairs")
BATCH_SAMPLERS = ("batch_sampler", "no_duplicates")
EVALUATORS = ("retrieval", "similarity", "mse")


@dataclass
class ModelConfig:
    name: str
    guide_name: str | None = None  # guide for GISTEmbed, teacher for the MSE evaluator
    max_seq_length: int | None = None


@dataclass
class DataConfig:
    train_path: str
    train_format: str
    # Evaluator name -> dataset file. Each one runs before and after training.
    eval: dict[str, str] = field(default_factory=dict)


@dataclass
class LossConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    epochs: int = 1
    batch_size: int = 16
    learning_rate: float = 5e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.1  # fraction of all training steps
    fp16: bool = False
    bf16: bool = False
    seed: int = 42
    logging_steps: int = 10
    # "no_duplicates" keeps two copies of the same text out of one batch. With several questions
    # per passage this stops a passage from being used as a negative for its own question.
    batch_sampler: str = "batch_sampler"


@dataclass
class HubConfig:
    repo_id: str | None = None  # the model is pushed only when this is set
    private: bool = False


@dataclass
class Config:
    run_name: str
    model: ModelConfig
    data: DataConfig
    loss: LossConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)
    hub: HubConfig = field(default_factory=HubConfig)
    output_dir: str = "outputs"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.data.train_format not in DATA_FORMATS:
            raise ValueError(f"data.train_format must be one of {DATA_FORMATS}")
        unknown = set(self.data.eval) - set(EVALUATORS)
        if unknown:
            raise ValueError(f"Unknown evaluators {sorted(unknown)}; choose from {EVALUATORS}")
        if "mse" in self.data.eval and not self.model.guide_name:
            raise ValueError("The mse evaluator needs model.guide_name as its teacher")
        if self.training.epochs < 1 or self.training.batch_size < 1:
            raise ValueError("training.epochs and training.batch_size must be at least 1")
        if self.training.batch_sampler not in BATCH_SAMPLERS:
            raise ValueError(f"training.batch_sampler must be one of {BATCH_SAMPLERS}")
        if not 0.0 <= self.training.warmup_ratio <= 1.0:
            raise ValueError("training.warmup_ratio must be between 0 and 1")


_SECTIONS = {
    "model": ModelConfig,
    "data": DataConfig,
    "loss": LossConfig,
    "training": TrainingConfig,
    "hub": HubConfig,
}


def _build(cls: type, values: dict[str, Any], where: str) -> Any:
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown keys in {where}: {sorted(unknown)}")
    try:
        return cls(**values)
    except TypeError as e:
        raise ValueError(f"Invalid {where}: {e}") from e


def _apply_override(raw: dict[str, Any], override: str) -> None:
    key, sep, value = override.partition("=")
    if not sep:
        raise ValueError(f"Override must look like section.key=value, got {override!r}")
    *parents, leaf = key.split(".")
    node = raw
    for parent in parents:
        node = node.setdefault(parent, {})
    parsed = yaml.safe_load(value)
    # YAML 1.1 reads "2e-5" as a string, so convert numeric strings explicitly.
    if isinstance(parsed, str):
        try:
            parsed = float(parsed)
        except ValueError:
            pass
    node[leaf] = parsed


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> Config:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    for override in overrides:
        _apply_override(raw, override)
    for name, cls in _SECTIONS.items():
        if name in raw:
            raw[name] = _build(cls, raw[name] or {}, name)
    config = _build(Config, raw, str(path))
    config.validate()
    return config
