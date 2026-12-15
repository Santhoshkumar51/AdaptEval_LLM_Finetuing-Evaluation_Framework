"""
Evaluates baseline and LoRA fine-tuned models on the held-out test split.

Evaluation is performed one model at a time so that low-VRAM GPUs do not
need to keep both the baseline and fine-tuned models in memory simultaneously.

Metrics:
    ROUGE-1 / ROUGE-2 / ROUGE-L F1 (aggregate and per sample)
    Response-only perplexity       (token-weighted over the whole test set)
    Average generation latency
    BERTScore F1 (optional, computed by the pipeline after models are released)

Outputs (one folder per job, outputs/<job_id>/):
    eval_metrics.json
    sample_predictions.jsonl
    per_sample_scores.jsonl
"""

import json
import logging
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.analysis import summarise_metrics
from src.tokenize_dataset import RESPONSE_MARKER, encode_example


logger = logging.getLogger(__name__)


# Default output folder. The pipeline passes a job-specific folder
# (outputs/<job_id>/) so runs never overwrite each other.
OUTPUT_DIR = "outputs/"

METRICS_FILENAME = "eval_metrics.json"
PREDICTIONS_FILENAME = "sample_predictions.jsonl"
PER_SAMPLE_FILENAME = "per_sample_scores.jsonl"

MAX_SEQ_LENGTH = 512        # same limit as training
MIN_RESPONSE_TOKENS = 16    # examples whose prompt leaves less room are skipped

MAX_NEW_TOKENS = 256
NUM_SAMPLE_OUTPUTS = 5


# =============================================================================
# Generation
# =============================================================================

def _generate_response(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(model.device)

    with torch.no_grad():

        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]

    text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    # Stop at the first invented "### Instruction / ### Response" turn.
    return re.split(r"###\s*(?:Instruction|Response)", text)[0].strip()


# =============================================================================
# Perplexity
# =============================================================================

def _response_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    texts: List[str],
    max_length: int = MAX_SEQ_LENGTH,
):
    """
    Response-only perplexity, conditioned on the instruction.

    Uses the same tokenization and masking as training (encode_example).
    Returns (per_sample, corpus, total_response_tokens, details):

        per_sample  exp(mean response-token NLL) for each example
        corpus      exp(total response NLL / total response tokens)
        details     per-example response NLL sums and token counts, used
                    for a confidence interval on the corpus perplexity
    """

    model.eval()

    per_sample: List[float] = []
    nll_sums: List[float] = []
    token_counts: List[int] = []

    total_nll = 0.0
    total_tokens = 0

    for text in texts:

        encoded = encode_example(text, tokenizer, max_length)

        n_tokens = encoded["response_tokens"]

        if n_tokens == 0:
            raise ValueError(
                "Example has no response tokens; filter it first."
            )

        input_ids = torch.tensor(
            [encoded["input_ids"]],
            device=model.device,
        )

        labels = torch.tensor(
            [encoded["labels"]],
            device=model.device,
        )

        with torch.no_grad():

            # HF returns the mean NLL over the non-masked target tokens.
            loss = model(
                input_ids=input_ids,
                labels=labels,
            ).loss.item()

        per_sample.append(float(np.exp(loss)))
        nll_sums.append(float(loss * n_tokens))
        token_counts.append(int(n_tokens))

        total_nll += loss * n_tokens
        total_tokens += n_tokens

    corpus = (
        float(np.exp(total_nll / total_tokens))
        if total_tokens
        else 0.0
    )

    details = {
        "response_nll": nll_sums,
        "response_tokens": token_counts,
    }

    return per_sample, corpus, total_tokens, details


def _drop_long_prompts(
    test_texts: List[str],
    tokenizer: PreTrainedTokenizer,
    max_length: int = MAX_SEQ_LENGTH,
) -> List[str]:
    """
    Remove examples whose prompt leaves no room for an answer within
    max_length tokens (generation would cut off the response marker and
    perplexity would have no response tokens).
    """

    kept = []

    for text in test_texts:

        prompt, _ = _split_prompt_and_reference(text)

        prompt_tokens = len(tokenizer(prompt)["input_ids"])

        if prompt_tokens <= max_length - MIN_RESPONSE_TOKENS:
            kept.append(text)

    if len(kept) < len(test_texts):
        logger.warning(
            "Skipped %d of %d test examples whose prompt is too long.",
            len(test_texts) - len(kept),
            len(test_texts),
        )

    return kept


# =============================================================================
# ROUGE
# =============================================================================

def _tokenize_for_rouge(text: str) -> List[str]:

    return re.findall(
        r"\w+|[^\w\s]",
        text.lower(),
        flags=re.UNICODE,
    )


def _lcs_length(a: List[str], b: List[str]) -> int:

    if not a or not b:
        return 0

    short, long_ = (a, b) if len(a) <= len(b) else (b, a)

    previous = [0] * (len(short) + 1)

    for token in long_:

        current = [0]

        for j, short_token in enumerate(short, start=1):

            if token == short_token:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))

        previous = current

    return previous[-1]


def _rouge_l_f1(prediction: str, reference: str) -> float:

    pred_tokens = _tokenize_for_rouge(prediction)
    ref_tokens = _tokenize_for_rouge(reference)

    if not pred_tokens or not ref_tokens:
        return 0.0

    lcs = _lcs_length(pred_tokens, ref_tokens)

    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def _rouge_n_f1(prediction: str, reference: str, n: int) -> float:
    """ROUGE-N F1 using the same tokenizer as ROUGE-L."""

    pred = _tokenize_for_rouge(prediction)
    ref = _tokenize_for_rouge(reference)

    if len(pred) < n or len(ref) < n:
        return 0.0

    pred_counts = Counter(
        tuple(pred[i:i + n]) for i in range(len(pred) - n + 1)
    )
    ref_counts = Counter(
        tuple(ref[i:i + n]) for i in range(len(ref) - n + 1)
    )

    overlap = sum((pred_counts & ref_counts).values())

    if overlap == 0:
        return 0.0

    precision = overlap / sum(pred_counts.values())
    recall = overlap / sum(ref_counts.values())

    return 2 * precision * recall / (precision + recall)


def _compute_rouge_l(
    predictions: List[str],
    references: List[str],
) -> float:
    """Aggregate ROUGE-L (mean of the per-sample F1 scores)."""

    if not predictions or not references:
        return 0.0

    scores = [
        _rouge_l_f1(pred, ref)
        for pred, ref in zip(predictions, references)
    ]

    return float(np.mean(scores))


# =============================================================================
# BERTScore (optional)
# =============================================================================

def compute_bertscore(
    predictions: List[str],
    references: List[str],
) -> Optional[List[float]]:
    """
    Per-sample BERTScore F1, or None if bert-score is missing or fails.

    Call this AFTER both LLMs have been released from the GPU.
    """

    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        logger.warning(
            "bert-score is not installed — skipping BERTScore."
        )
        return None

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"

        _, _, f1 = bert_score_fn(
            predictions,
            references,
            lang="en",
            device=device,
            batch_size=16,
            verbose=False,
        )

        return [round(float(x), 4) for x in f1.tolist()]

    except Exception:
        logger.exception("BERTScore failed — storing null.")
        return None


# =============================================================================
# Prompt / reference handling
# =============================================================================

def _split_prompt_and_reference(text: str):
    """
    Split a formatted example at the response marker.

    The prompt ends with "### Response:\\n", exactly as in training, so the
    model is evaluated on the same boundary it was trained on.
    """

    if RESPONSE_MARKER not in text:
        return text, ""

    split_at = text.index(RESPONSE_MARKER) + len(RESPONSE_MARKER)

    return text[:split_at], text[split_at:].strip()


# =============================================================================
# Single-model evaluation
# =============================================================================

def evaluate_single_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    test_dataset: Dataset,
    model_label: str,
) -> Dict[str, Any]:
    """
    Evaluate exactly one model at a time.

    Returns:
        {
            "rouge_l": float,
            "rouge_1": float,
            "rouge_2": float,
            "perplexity": float,         # response-only, token-weighted
            "response_tokens": int,
            "num_examples": int,
            "avg_latency_s": float,
            "predictions": [...],
            "references": [...],
            "prompts": [...],
            "per_sample": {
                "rouge_1": [...], "rouge_2": [...], "rouge_l": [...],
                "perplexity": [...],
                "response_nll": [...], "response_tokens": [...]
            }
        }
    """

    if "text" not in test_dataset.column_names:
        raise ValueError("test_dataset must contain a 'text' column.")

    test_texts = _drop_long_prompts(
        list(test_dataset["text"]),
        tokenizer,
    )

    if not test_texts:
        raise ValueError("test_dataset is empty.")

    prompts = []
    references = []

    for text in test_texts:
        prompt, reference = _split_prompt_and_reference(text)
        prompts.append(prompt)
        references.append(reference)

    logger.info(
        "Generating %s model responses (%d examples)...",
        model_label,
        len(prompts),
    )

    predictions: List[str] = []
    latencies: List[float] = []

    for prompt in prompts:

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        started = time.perf_counter()

        predictions.append(
            _generate_response(model, tokenizer, prompt)
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latencies.append(time.perf_counter() - started)

    logger.info("Computing %s ROUGE...", model_label)

    rouge_l = _compute_rouge_l(predictions, references)

    rouge_l_scores = [
        _rouge_l_f1(p, r) for p, r in zip(predictions, references)
    ]
    rouge_1_scores = [
        _rouge_n_f1(p, r, 1) for p, r in zip(predictions, references)
    ]
    rouge_2_scores = [
        _rouge_n_f1(p, r, 2) for p, r in zip(predictions, references)
    ]

    # Sanity check: per-sample mean must equal the aggregate ROUGE-L.
    if abs(float(np.mean(rouge_l_scores)) - rouge_l) > 1e-9:
        logger.warning(
            "Per-sample ROUGE-L mean differs from aggregate ROUGE-L!"
        )

    logger.info("Computing %s perplexity...", model_label)

    (
        perplexity_scores,
        perplexity,
        response_tokens,
        ppl_details,
    ) = _response_perplexity(
        model,
        tokenizer,
        test_texts,
    )

    def r4(values):
        return [round(float(v), 4) for v in values]

    return {
        "rouge_l": round(rouge_l, 4),
        "perplexity": round(perplexity, 4),
        "response_tokens": response_tokens,
        "num_examples": len(test_texts),
        "rouge_1": round(float(np.mean(rouge_1_scores)), 4),
        "rouge_2": round(float(np.mean(rouge_2_scores)), 4),
        "avg_latency_s": round(float(np.mean(latencies)), 3),
        "predictions": predictions,
        "references": references,
        "prompts": prompts,
        "per_sample": {
            "rouge_1": r4(rouge_1_scores),
            "rouge_2": r4(rouge_2_scores),
            "rouge_l": r4(rouge_l_scores),
            "perplexity": r4(perplexity_scores),
            "response_nll": r4(ppl_details["response_nll"]),
            "response_tokens": ppl_details["response_tokens"],
        },
    }


# =============================================================================
# Sample comparison
# =============================================================================

def build_sample_comparisons(
    baseline_result: Dict[str, Any],
    finetuned_result: Dict[str, Any],
    n: int = NUM_SAMPLE_OUTPUTS,
) -> List[Dict[str, str]]:

    samples = []

    count = min(
        n,
        len(baseline_result["predictions"]),
        len(finetuned_result["predictions"]),
    )

    for i in range(count):

        samples.append(
            {
                "input": baseline_result["prompts"][i],
                "baseline_output": baseline_result["predictions"][i],
                "finetuned_output": finetuned_result["predictions"][i],
                "reference": baseline_result["references"][i],
            }
        )

    return samples


# =============================================================================
# Save evaluation outputs
# =============================================================================

def save_evaluation_results(
    baseline_result: Dict[str, Any],
    finetuned_result: Dict[str, Any],
    output_dir: str = OUTPUT_DIR,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Save metrics, sample predictions and per-sample scores.

    output_dir should be job-specific (outputs/<job_id>/). metadata (model
    ID, seed, configuration, ...) is stored next to the metrics together
    with an evaluation timestamp.
    """

    metrics = summarise_metrics(baseline_result, finetuned_result)

    os.makedirs(output_dir, exist_ok=True)

    metrics_file = os.path.join(output_dir, METRICS_FILENAME)
    predictions_file = os.path.join(output_dir, PREDICTIONS_FILENAME)
    per_sample_file = os.path.join(output_dir, PER_SAMPLE_FILENAME)

    saved = dict(metrics)

    saved["metadata"] = {
        **(metadata or {}),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_test_examples": baseline_result.get("num_examples"),
        "max_new_tokens": MAX_NEW_TOKENS,
        "response_tokens": {
            "baseline": baseline_result.get("response_tokens"),
            "finetuned": finetuned_result.get("response_tokens"),
        },
        "perplexity_definition": (
            "exp(total response-token NLL / number of response tokens), "
            "conditioned on the instruction"
        ),
    }

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2, default=str)

    logger.info("Metrics saved → %s", metrics_file)

    samples = build_sample_comparisons(baseline_result, finetuned_result)

    with open(predictions_file, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")

    logger.info("Sample predictions saved → %s", predictions_file)

    base_ps = baseline_result.get("per_sample", {})
    tuned_ps = finetuned_result.get("per_sample", {})

    def pick(ps, i):
        return {k: v[i] for k, v in ps.items() if v and i < len(v)}

    with open(per_sample_file, "w", encoding="utf-8") as f:
        for i in range(len(baseline_result["prompts"])):
            f.write(
                json.dumps(
                    {
                        "index": i,
                        "baseline": pick(base_ps, i),
                        "finetuned": pick(tuned_ps, i),
                    }
                )
                + "\n"
            )

    logger.info("Per-sample scores saved → %s", per_sample_file)

    logger.info(
        "Evaluation complete — "
        "Baseline: ROUGE-L=%.4f | Perplexity=%.2f | "
        "Fine-tuned: ROUGE-L=%.4f | Perplexity=%.2f",
        metrics["baseline"]["rouge_l"],
        metrics["baseline"]["perplexity"],
        metrics["finetuned"]["rouge_l"],
        metrics["finetuned"]["perplexity"],
    )

    return metrics