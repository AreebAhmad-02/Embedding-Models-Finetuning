# Fine-Tuning Embedding Models for Retrieval over Scanned Tax Documents

Off-the-shelf embedding models are trained on general web text, so they often miss what matters in specialised documents: tax brackets, legal phrasing, rate thresholds. This project builds a retrieval pipeline for **scanned San Francisco tax and legal documents** and shows that **fine-tuning the embedding model on synthetic, domain-specific data** improves how often the right passage is retrieved.

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="Sentence Transformers" src="https://img.shields.io/badge/Sentence%20Transformers-fine--tuning-orange">
  <img alt="LlamaIndex" src="https://img.shields.io/badge/LlamaIndex-chunking%20%26%20data-6E44FF">
  <img alt="Google Vision" src="https://img.shields.io/badge/Google%20Vision-OCR-4285F4?logo=googlecloud&logoColor=white">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-models-FFD21E?logo=huggingface&logoColor=black">
  <a href="https://github.com/AreebAhmad-02/Embedding-Models-Finetuning/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/AreebAhmad-02/Embedding-Models-Finetuning/actions/workflows/ci.yml/badge.svg"></a>
</p>

[Results](#-results) · [Architecture](#️-architecture) · [Quickstart](#-quickstart) · [Models](#-published-models) · [Structure](#-repository-structure)

## ✨ Highlights

- **End-to-end pipeline:** OCR of scanned PDFs, cleaning, chunking, synthetic data generation, fine-tuning and evaluation.
- **No hand-labelled data:** an LLM writes the training and evaluation examples.
- **One YAML file per experiment:** four training objectives run through the same trainer.
- **Before-and-after evaluation:** every training run scores the base model first, then the fine-tuned one.

## 📊 Results

### Retrieval

Fine-tuning **BGE-small** with Multiple Negatives Ranking Loss on synthetic question–passage pairs, evaluated on a held-out set of 103 questions over 52 held-out passages. These figures are the ones recorded in the [training notebook](notebooks/Fine_tuning_Embedding_Models.ipynb):

| Metric | Before fine-tuning | After fine-tuning | Change |
|---|---|---|---|
| Accuracy@1 (right passage ranked first) | 59.2% | **64.1%** | +4.9 pts |
| Accuracy@3 | 80.6% | **81.6%** | +1.0 pts |
| Accuracy@5 | 86.4% | **86.4%** | +0.0 pts |
| Accuracy@10 | 91.3% | **93.2%** | +1.9 pts |
| MRR@10 | 0.711 | **0.735** | +0.024 |
| NDCG@10 | 0.760 | **0.783** | +0.022 |

The biggest gain is at rank 1: the right passage comes first more often, which matters most when only the top few results are passed to an LLM.

### Retrieval with reranker

Re-ordering the fine-tuned model's top 10 results with a pre-trained cross-encoder (not trained on this data) raises rank-1 accuracy on the same held-out questions. These are scores of the two-stage pipeline (embedding model + reranker), not of the embedding model alone.

| Metric | Fine-tuned model only | + `bge-reranker-base` | + `bge-reranker-large` |
|---|---|---|---|
| Accuracy@1 | 64.1% | 75.7% | **76.7%** |
| Accuracy@3 | 81.6% | 87.4% | 87.4% |
| Accuracy@5 | 86.4% | 90.3% | 90.3% |
| Accuracy@10 | 93.2% | 93.2% | 93.2% |
| MRR@10 | 0.735 | 0.819 | 0.826 |

Accuracy@10 is unchanged because the reranker only re-orders the same 10 candidates. With 103 questions, one question is about 1 point, so the difference between the two rerankers is within noise, and the better one was picked on this held-out set. Reproduce with:

```bash
python scripts/rerank_eval.py --model Areeb-02/bge-small-en-MultiplrRankingLoss-Tax-dataset \
    --reranker BAAI/bge-reranker-base --reranker BAAI/bge-reranker-large \
    --errors-output wrong_at_1.json
```

The method and a self-contained Colab version are at the end of the [training notebook](notebooks/Fine_tuning_Embedding_Models.ipynb).

## 🏗️ Architecture

![Pipeline architecture: data preparation, synthetic data generation, fine-tuning and evaluation](assets/architecture.png)

### 1. OCR of scanned documents

The source PDFs are scanned images, so the text first has to be read. The OCR step ([`data/ocr.py`](src/embedding_finetuning/data/ocr.py)) sends the PDFs from Google Cloud Storage to the **Google Cloud Vision** API asynchronously in 100-page batches, collects the JSON results batch by batch, and removes the number-only lines that the legal documents' line numbering leaves in the OCR output, before saving clean text (`data/processed/`).

### 2. Synthetic training data

There are no labelled questions for these documents, so an LLM generates them. Each passage is given to **Zephyr-7B-beta** ([`HuggingFaceH4/zephyr-7b-beta`](https://huggingface.co/HuggingFaceH4/zephyr-7b-beta), 4-bit quantised), which writes:

- **Question → passage pairs**: questions a user might ask that the passage answers (238 training and 103 evaluation questions).
- **Anchor → positive pairs with a similarity score**: two related statements and how similar they are (132 training and 35 evaluation pairs).

Training and evaluation questions come from **different passages**, so the evaluation measures generalisation to unseen text. The dataset is published as [Areeb-02/Q-corpus-sales-tax](https://huggingface.co/datasets/Areeb-02/Q-corpus-sales-tax).

### 3. Comparing training objectives

| Loss | Base model | Data it needs | Outcome |
|---|---|---|---|
| **Multiple Negatives Ranking Loss** | [`BAAI/bge-small-en`](https://huggingface.co/BAAI/bge-small-en) | Question → passage pairs; other passages in the batch act as negatives | Clear retrieval gains (table above) |
| **CoSENT** and **AnglE** | [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5) | Pairs with graded similarity scores | Did not improve similarity correlation on this small set; the LLM-generated scores were likely too noisy |
| **GISTEmbed** | [`microsoft/mpnet-base`](https://huggingface.co/microsoft/mpnet-base), guided by [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) | Anchor → positive pairs (the question–passage pairs); a guide model filters false negatives | Exploratory; see the note below |

> [!NOTE]
> Treat this comparison as exploratory. Only the Multiple Negatives Ranking result has a before-and-after retrieval evaluation recorded in the notebook.
> - **CoSENT and AnglE:** in the notebook, the AnglE loss replaces the CoSENT loss before the training cell, and both uploads use the same model object. The two published models may not reflect two separate training runs.
> - **GISTEmbed:** the saved output of the training cell is a GPU out-of-memory error.
> - **Scored pairs:** many evaluation passages share some text with training passages.
>
> The configs in [`configs/train/`](configs/train/) run each objective as a separate experiment.

On this data, **training on question–passage pairs is the practical starting point**: it needs no similarity labels, so it is not limited by how well the LLM can score similarity.

## 🤗 Published models

- [Areeb-02/bge-small-en-MultiplrRankingLoss-Tax-dataset](https://huggingface.co/Areeb-02/bge-small-en-MultiplrRankingLoss-Tax-dataset): the best-performing model above
- [Areeb-02/bge-large-en-v1.5-AngleLoss-25-Epochs](https://huggingface.co/Areeb-02/bge-large-en-v1.5-AngleLoss-25-Epochs)
- [Areeb-02/bge-large-en-v1.5-CosentLoss](https://huggingface.co/Areeb-02/bge-large-en-v1.5-CosentLoss)
- [Areeb-02/mpnet-base-GISTEmbedLoss-MSEE_Evaluator-salestax-docs](https://huggingface.co/Areeb-02/mpnet-base-GISTEmbedLoss-MSEE_Evaluator-salestax-docs)

Dataset: [`Areeb-02/Q-corpus-sales-tax`](https://huggingface.co/datasets/Areeb-02/Q-corpus-sales-tax) (synthetic question → passage pairs).

Use the fine-tuned model like any Sentence Transformers model:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Areeb-02/bge-small-en-MultiplrRankingLoss-Tax-dataset")
query = model.encode("What is the tax rate for gross receipts between $1M and $2.5M?")
passages = model.encode(["...", "..."])
```

## 🚀 Quickstart

Python 3.10 or newer. Run all commands from the repository root.

```bash
pip install -e ".[train,dev]"

# Fine-tune the best model: evaluates the baseline, trains, then evaluates again
python scripts/train.py --config configs/train/bge_small_mnrl.yaml

# Compare any models on the held-out questions
python scripts/evaluate.py --model BAAI/bge-small-en --model outputs/bge_small_mnrl/model
```

Each run writes to `outputs/<run_name>/`: the resolved `config.json`, `metrics_baseline.json`, `metrics_finetuned.json`, `report.md` and the final `model/`. The final model is the one from the last training step, so the evaluation set is never used to pick a checkpoint.

Override any setting without editing the YAML:

```bash
python scripts/train.py --config configs/train/bge_small_mnrl.yaml --set training.epochs=3
```

To publish a model, run `huggingface-cli login`, then add `--set hub.repo_id=<user>/<model-name>`. Nothing is uploaded unless `hub.repo_id` is set.

| Config | Loss | Base model |
|---|---|---|
| [`bge_small_mnrl.yaml`](configs/train/bge_small_mnrl.yaml) | Multiple Negatives Ranking | `BAAI/bge-small-en` |
| [`bge_large_cosent.yaml`](configs/train/bge_large_cosent.yaml) | CoSENT | `BAAI/bge-large-en-v1.5` |
| [`bge_large_angle.yaml`](configs/train/bge_large_angle.yaml) | AnglE | `BAAI/bge-large-en-v1.5` |
| [`mpnet_gist.yaml`](configs/train/mpnet_gist.yaml) | GISTEmbed | `microsoft/mpnet-base` |

The `bge-large` and GISTEmbed configs need a GPU.

### Rebuilding the data

The datasets are committed, so these steps are only needed for new documents. Their output goes to `outputs/data/` and does not overwrite the committed files.

```bash
pip install -e ".[ocr,chunk,synthetic]"

# 1. OCR (needs GOOGLE_APPLICATION_CREDENTIALS and a Cloud Storage bucket)
python scripts/ocr.py --source gs://BUCKET/doc.pdf --destination gs://BUCKET/ocr/doc/ --output-dir outputs/data/ocr/doc

# 2. Remove number-only lines
python scripts/preprocess.py outputs/data/ocr/doc/batch0.txt --output-dir outputs/data/clean

# 3. Chunk into train and eval passages (inputs are set in the YAML)
python scripts/chunk.py --config configs/data/chunking.yaml

# 4. Generate synthetic questions (needs a GPU); use --task scored_pairs for scored pairs
python scripts/generate_synthetic.py --task qa --corpus outputs/data/chunks/train_corpus.json --output outputs/data/synthetic/train_qa.json
```

LLM output is sampled, so regenerated data will differ from the committed datasets.

### Development

```bash
ruff check src scripts tests
pytest
```

CI runs both on every push to `main` and on pull requests. `make install`, `make test`, `make train` and `make evaluate` are shortcuts.

## 📁 Repository structure

```
├── src/embedding_finetuning/
│   ├── config.py            # Typed YAML config with validation
│   ├── data/                # OCR, cleaning, chunking, synthetic generation, schemas, loaders
│   ├── models/losses.py     # Loss registry: MNRL, CoSENT, AnglE, GISTEmbed
│   ├── training/trainer.py  # Baseline eval → train → final eval → save
│   ├── evaluation/          # Retrieval, similarity and MSE evaluators, comparison report
│   └── utils/
├── scripts/                 # Command line entry points
├── configs/                 # One YAML per experiment, plus chunking settings
├── tests/
├── assets/                  # README images
├── notebooks/               # Original Colab experiments, with their recorded outputs
└── data/
    ├── raw/                 # Source PDFs
    ├── processed/           # OCR output and cleaned text
    └── synthetic/
        ├── qa_pairs/        # Question → passage pairs (train / eval)
        └── scored_pairs/    # Anchor → positive pairs with scores (train / eval)
```

## 📓 Notebooks

The original experiments are in [`notebooks/`](notebooks/) and were written for **Google Colab**. They are kept as a record of how the published results were produced. Their code still uses the original Colab paths (`/content/...`). The package in `src/` is the maintained version of the pipeline.

## 👤 Author

**Areeb Ahmad Chaudhry**: [website](https://areebahmad-02.github.io) · [Google Scholar](https://scholar.google.com/citations?user=gaDnnFwAAAAJ) · [GitHub](https://github.com/AreebAhmad-02)
