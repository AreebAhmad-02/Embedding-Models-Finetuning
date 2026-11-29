"""Generate synthetic training data with an LLM (Zephyr-7B-beta by default).

Generation is decoupled from the model: the dataset builders accept any ``prompt -> text``
callable, which keeps them testable without a GPU.
"""

import logging
import re
import uuid
from collections.abc import Callable

from embedding_finetuning.data.schemas import QADataset, ScoredPairDataset

logger = logging.getLogger(__name__)
Generator = Callable[[str], str]

QA_PROMPT = """\
Context information is below.

---------------------
{context_str}
---------------------

Given the context information and no prior knowledge.
generate only questions based on the below query.

You are a Teacher/ Professor. Your task is to setup \
{num_questions_per_chunk} questions for an upcoming \
quiz/examination. The questions should be diverse in nature \
across the document. Restrict the questions to the \
context information provided."
"""

SCORED_PAIR_PROMPT = """\
Context information is below.

---------------------
{context_str}
---------------------

Given the context information and no prior knowledge,
generate anchor and positive pairs based on the below query.

You are an NLP specialist. Your task is to identify only \
{num_pairs_per_chunk} anchor-positive pairs for semantic similarity. \
For each pair, also provide a similarity score as a float point value. \
The similarity score should be between 0 and 1. Provide only the pairs and similarity \
scores without any additional explanation or description.

The Format of your answer should be:
Anchor: [anchor sentence] | Positive: [positive sentence] | Similarity-Score: [score]

Only provide the pairs and similarity scores in this exact format.
"""

ZEPHYR_TEMPLATE = "<|system|>\n</s>\n<|user|>\n{prompt}</s>\n<|assistant|>\n"

PAIR_PATTERN = re.compile(
    r"Anchor:\s*(.*?)\s*Positive:\s*(.*?)\s*Similarity-Score:\s*(\d+(?:\.\d+)?)", re.DOTALL
)


def parse_questions(response: str, limit: int) -> list[str]:
    lines = response.strip().split("\n")
    questions = (re.sub(r"^\d+[\).\s]", "", line).strip() for line in lines)
    return [q for q in questions if q][:limit]


def parse_scored_pairs(response: str) -> list[tuple[str, str, float]]:
    """Extract (anchor, positive, score), dropping '|' separators and invalid scores."""
    pairs = []
    for anchor, positive, raw_score in PAIR_PATTERN.findall(response):
        anchor, positive = anchor.strip(" |\n"), positive.strip(" |\n")
        score = float(raw_score)
        if anchor and positive and 0.0 <= score <= 1.0:
            pairs.append((anchor, positive, score))
    return pairs


def generate_qa_dataset(
    corpus: dict[str, str], generate: Generator, questions_per_chunk: int = 2
) -> QADataset:
    queries, relevant_docs = {}, {}
    for node_id, text in corpus.items():
        prompt = QA_PROMPT.format(context_str=text, num_questions_per_chunk=questions_per_chunk)
        questions = parse_questions(generate(prompt), questions_per_chunk)
        if len(questions) < questions_per_chunk:
            logger.warning("Only %d questions for passage %s", len(questions), node_id)
        for question in questions:
            query_id = str(uuid.uuid4())
            queries[query_id] = question
            relevant_docs[query_id] = [node_id]
    return QADataset(queries=queries, corpus=corpus, relevant_docs=relevant_docs)


def generate_scored_pair_dataset(
    corpus: dict[str, str], generate: Generator, pairs_per_chunk: int = 1
) -> ScoredPairDataset:
    anchors, positives, similarities, contexts = {}, {}, {}, {}
    for node_id, text in corpus.items():
        prompt = SCORED_PAIR_PROMPT.format(context_str=text, num_pairs_per_chunk=pairs_per_chunk)
        pairs = parse_scored_pairs(generate(prompt))
        if len(pairs) < pairs_per_chunk:
            logger.warning("Only %d pairs for passage %s", len(pairs), node_id)
        # Every parsed pair is kept, even if the model returned more than requested.
        for anchor, positive, score in pairs:
            pair_id = str(uuid.uuid4())
            anchors[pair_id] = anchor
            positives[pair_id] = positive
            similarities[pair_id] = score
            contexts[pair_id] = node_id
    return ScoredPairDataset(
        anchors=anchors,
        positives=positives,
        similarities=similarities,
        corpus=corpus,
        anchor_contexts=contexts,
    )


def load_huggingface_generator(
    model_name: str = "HuggingFaceH4/zephyr-7b-beta",
    load_in_4bit: bool = True,
    max_new_tokens: int = 256,
    do_sample: bool = True,
) -> Generator:
    """Load a chat model and return a ``prompt -> completion`` function.

    4-bit loading needs a CUDA GPU. The prompt template is Zephyr's.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_kwargs: dict = {"device_map": "auto"}
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    sampling = {"temperature": 0.7, "top_k": 50, "top_p": 0.95} if do_sample else {}

    def generate(prompt: str) -> str:
        # The template already contains the special tokens.
        inputs = tokenizer(ZEPHYR_TEMPLATE.format(prompt=prompt), return_tensors="pt")
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=tokenizer.eos_token_id,
                **sampling,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    return generate
