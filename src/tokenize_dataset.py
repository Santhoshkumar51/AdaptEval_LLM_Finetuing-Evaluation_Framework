"""
Loads processed instruction-response JSONL files and tokenizes them.

Training labels
---------------
The full formatted text is tokenized ONCE (with character offsets). Every
token that starts at or after the end of the "### Response:\\n" marker is a
response token and keeps its label; every other token (BOS, instruction,
marker) is masked with -100. An EOS token is appended to each response so
the model learns when to stop generating.

No padding is applied here. The Trainer's DataCollatorForSeq2Seq pads each
batch dynamically and pads the labels with -100, so padding never
contributes to the loss.

The same encode_example() function is used for training and for the
response-only perplexity in src/evaluate.py, so both use identical
tokenization and masking.
"""

import logging
from typing import Any, Dict, List

from datasets import DatasetDict, load_dataset
from transformers import PreTrainedTokenizer


logger = logging.getLogger(__name__)


# The generation prompt ends exactly here; everything after it is the answer.
RESPONSE_MARKER = "### Response:\n"

IGNORE_INDEX = -100


# Counters filled while mapping, reported once per dataset.
_STATS: Dict[str, int] = {}


def _reset_stats() -> None:
    _STATS.update(
        examples=0,
        no_marker=0,
        boundary_straddle=0,
        truncated=0,
        eos_added=0,
    )


_reset_stats()


def encode_example(
    text: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    add_eos: bool = True,
) -> Dict[str, Any]:
    """
    Tokenize one formatted example without padding.

    Returns {"input_ids", "labels", "response_tokens"}; labels are -100
    for everything except the response.
    """

    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(
            "A fast tokenizer is required (return_offsets_mapping)."
        )

    encoded = tokenizer(
        text,
        truncation=False,
        return_offsets_mapping=True,
    )

    input_ids: List[int] = list(encoded["input_ids"])
    offsets = encoded["offset_mapping"]

    _STATS["examples"] += 1

    marker_pos = text.find(RESPONSE_MARKER)

    if marker_pos == -1:

        _STATS["no_marker"] += 1

        labels = list(input_ids)

    else:

        response_start = marker_pos + len(RESPONSE_MARKER)

        labels = []

        for token_id, (start, end) in zip(input_ids, offsets):

            if start >= response_start and end > start:
                labels.append(token_id)
            else:
                labels.append(IGNORE_INDEX)

            # A token that spans the prompt/response boundary is treated as
            # prompt text. This should be rare with the "\n" boundary.
            if start < response_start < end:
                _STATS["boundary_straddle"] += 1

    eos_id = tokenizer.eos_token_id

    if len(input_ids) > max_length:

        # Truncated responses must not end with EOS.
        _STATS["truncated"] += 1

        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    elif add_eos and eos_id is not None and len(input_ids) < max_length:

        input_ids.append(eos_id)
        labels.append(eos_id)

        _STATS["eos_added"] += 1

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_tokens": sum(
            1 for label in labels[1:] if label != IGNORE_INDEX
        ),
    }


def _tokenize_and_mask(
    examples: Dict,
    tokenizer: PreTrainedTokenizer,
    max_length: int,
) -> Dict:
    """Batch function for datasets.map(). The raw `text` is kept."""

    input_ids = []
    attention_mask = []
    labels = []

    for text in examples["text"]:

        encoded = encode_example(text, tokenizer, max_length)

        input_ids.append(encoded["input_ids"])
        attention_mask.append([1] * len(encoded["input_ids"]))
        labels.append(encoded["labels"])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def tokenize_dataset(
    train_file: str,
    val_file: str,
    test_file: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512,
) -> DatasetDict:

    logger.info("Loading dataset splits...")

    raw_dataset = load_dataset(
        "json",
        data_files={
            "train": train_file,
            "val": val_file,
            "test": test_file,
        },
    )

    logger.info(
        "Split sizes — Train: %d | Val: %d | Test: %d",
        len(raw_dataset["train"]),
        len(raw_dataset["val"]),
        len(raw_dataset["test"]),
    )

    logger.info("Tokenizing with max_length=%d...", max_length)

    _reset_stats()

    tokenized_dataset = raw_dataset.map(
        lambda examples: _tokenize_and_mask(
            examples,
            tokenizer,
            max_length,
        ),
        batched=True,
        desc="Tokenizing",
    )

    logger.info(
        "Tokenization complete — examples: %d | EOS appended: %d | "
        "truncated: %d | no response marker: %d | "
        "boundary-straddling tokens: %d",
        _STATS["examples"],
        _STATS["eos_added"],
        _STATS["truncated"],
        _STATS["no_marker"],
        _STATS["boundary_straddle"],
    )

    if _STATS["no_marker"] or _STATS["boundary_straddle"]:
        logger.warning(
            "Some examples have no response marker or a token that spans "
            "the prompt/response boundary. Inspect them before trusting "
            "the loss values."
        )

    return tokenized_dataset