PYTHON ?= python
CONFIG ?= configs/train/bge_small_mnrl.yaml
MODEL ?= BAAI/bge-small-en

.PHONY: install install-all lint test chunk train evaluate

install:
	$(PYTHON) -m pip install -e ".[train,dev]"

install-all:
	$(PYTHON) -m pip install -e ".[train,chunk,ocr,synthetic,dev]"

lint:
	ruff check src scripts tests

test:
	$(PYTHON) -m pytest

chunk:
	$(PYTHON) scripts/chunk.py --config configs/data/chunking.yaml

train:
	$(PYTHON) scripts/train.py --config $(CONFIG)

evaluate:
	$(PYTHON) scripts/evaluate.py --model $(MODEL)
