from pathlib import Path

import pytest

from embedding_finetuning.config import load_config
from embedding_finetuning.data.loaders import load_columns
from embedding_finetuning.models.losses import get_loss_spec

ROOT = Path(__file__).parent.parent
CONFIGS = sorted((ROOT / "configs" / "train").glob("*.yaml"))
BEST = ROOT / "configs" / "train" / "bge_small_mnrl.yaml"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_match_their_data(path):
    config = load_config(path)
    spec = get_loss_spec(config.loss.name)
    data = config.data
    columns = load_columns(ROOT / data.train_path, data.train_format, spec.needs_score)
    assert len({len(values) for values in columns.values()}) == 1
    assert list(columns)[:2] == ["anchor", "positive"]
    assert ("score" in columns) == spec.needs_score
    assert bool(config.model.guide_name) >= spec.needs_guide
    assert all((ROOT / p).is_file() for p in config.data.eval.values())


def test_overrides():
    config = load_config(BEST, ["training.epochs=1", "training.learning_rate=3e-5"])
    assert config.training.epochs == 1
    assert config.training.learning_rate == pytest.approx(3e-5)


@pytest.mark.parametrize(
    "override",
    ["training.epoch=1", "data.train_format=csv", "training.warmup_ratio=2", "no-equals"],
)
def test_bad_config_is_rejected(override):
    with pytest.raises(ValueError):
        load_config(BEST, [override])


def test_score_loss_rejects_unscored_data():
    config = load_config(BEST)
    with pytest.raises(ValueError, match="similarity scores"):
        load_columns(ROOT / config.data.train_path, "qa_pairs", needs_score=True)
