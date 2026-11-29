"""Registry of the training objectives compared in this project."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LossSpec:
    class_name: str  # attribute of sentence_transformers.losses
    needs_score: bool = False
    needs_guide: bool = False


LOSSES = {
    "mnrl": LossSpec("MultipleNegativesRankingLoss"),
    "cosent": LossSpec("CoSENTLoss", needs_score=True),
    "angle": LossSpec("AnglELoss", needs_score=True),
    "gist": LossSpec("GISTEmbedLoss", needs_guide=True),
}


def get_loss_spec(name: str) -> LossSpec:
    try:
        return LOSSES[name]
    except KeyError:
        raise ValueError(f"Unknown loss {name!r}; choose from {sorted(LOSSES)}") from None


def build_loss(name: str, model: Any, guide: Any = None, params: dict | None = None) -> Any:
    from sentence_transformers import losses

    spec = get_loss_spec(name)
    loss_cls = getattr(losses, spec.class_name)
    if spec.needs_guide:
        if guide is None:
            raise ValueError(f"Loss {name!r} requires model.guide_name")
        return loss_cls(model, guide, **(params or {}))
    return loss_cls(model, **(params or {}))
