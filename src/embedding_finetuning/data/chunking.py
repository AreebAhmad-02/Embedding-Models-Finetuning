"""Split cleaned documents into passages and hold some out for evaluation."""

import random
from collections.abc import Sequence


def chunk_files(files: Sequence[str], chunk_size: int = 524, chunk_overlap: int = 20) -> dict:
    """Return {node_id: passage text} using the LlamaIndex sentence splitter."""
    from llama_index.core import SimpleDirectoryReader
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import MetadataMode

    documents = SimpleDirectoryReader(input_files=list(files)).load_data()
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(documents)
    return {n.node_id: n.get_content(metadata_mode=MetadataMode.NONE) for n in nodes}


def split_corpus(
    corpus: dict[str, str], eval_fraction: float = 0.2, seed: int = 42
) -> tuple[dict[str, str], dict[str, str]]:
    """Random passage-level split into (train, eval).

    Neighbouring chunks share ``chunk_overlap`` tokens. For a strictly unseen evaluation
    set, hold out whole documents instead.
    """
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError("eval_fraction must be between 0 and 1")
    if len(corpus) < 2:
        raise ValueError("Need at least two passages to split")
    ids = list(corpus)
    random.Random(seed).shuffle(ids)
    n_eval = min(len(ids) - 1, max(1, round(len(ids) * eval_fraction)))
    held_out = set(ids[:n_eval])
    return (
        {k: v for k, v in corpus.items() if k not in held_out},
        {k: v for k, v in corpus.items() if k in held_out},
    )
