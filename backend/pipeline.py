"""
AdaptEval pipeline.py

Connects FastAPI routes to the src/ training modules.
Updates JOB_STORE at every stage so the frontend polling
/status always sees the current state.

TEST_MODE = True  → safe local testing, no GPU or model needed
TEST_MODE = False → real QLoRA fine-tuning pipeline
"""

import gc
import json
import logging
import math
import os
import shutil
import time
from typing import Any, Dict, List

import numpy as np
import torch
import yaml

from src.analysis import build_analysis, summarise_metrics


logger = logging.getLogger(__name__)


# ── Config paths ──────────────────────────────────────────────────────────────

CONFIG_LORA = "configs/lora_config.yaml"
CONFIG_TRAINING = "configs/training_config.yaml"
ADAPTER_BASE = "adapters"


# ── Switch between local testing and real training ────────────────────────────

# True  → safe on any laptop, no GPU required, returns realistic dummy results
# False → real QLoRA pipeline, requires CUDA GPU
#
# Never use test-mode numbers in the paper.
TEST_MODE = False
# TEST_MODE = os.getenv("ADAPTEVAL_TEST_MODE", "true").strip().lower() != "false"


# =============================================================================
# Helpers
# =============================================================================

def _load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file and return as a dict."""

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _set_status(
    job_store: Dict,
    job_id: str,
    status: str,
    **kwargs,
) -> None:
    """
    Update a job's status in the shared JOB_STORE dict.

    Any additional keyword arguments such as progress, results,
    or error are merged directly into the job's state entry.
    """

    job_store[job_id]["status"] = status

    for key, val in kwargs.items():
        job_store[job_id][key] = val

    logger.info("Job %s → %s", job_id[:8], status)


def _count_lines(path: str) -> int:
    """Return number of non-empty lines in a file."""

    try:
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    except FileNotFoundError:
        return 0


def _clear_gpu_memory() -> None:
    """
    Release unused Python objects and CUDA cached memory.

    This is important on low-VRAM GPUs because AdaptEval evaluates
    the baseline and fine-tuned models sequentially.
    """

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _build_step_history(log_history: List[Dict]) -> List[Dict[str, Any]]:
    """
    Step-level loss curve from trainer.state.log_history.

    Train loss is logged every `logging_steps`, eval loss every `eval_steps`,
    so most rows have eval_loss = None. The chart connects the gaps.
    """

    rows: Dict[int, Dict[str, Any]] = {}

    def row(step: int) -> Dict[str, Any]:
        return rows.setdefault(
            step,
            {"step": step, "epoch": None, "train_loss": None, "eval_loss": None},
        )

    for entry in log_history:

        step = entry.get("step")

        if step is None:
            continue

        step = int(step)

        if "eval_loss" in entry:
            target = row(step)
            target["eval_loss"] = round(float(entry["eval_loss"]), 4)

        elif "loss" in entry:
            target = row(step)
            target["train_loss"] = round(float(entry["loss"]), 4)

        else:
            continue

        if entry.get("epoch") is not None:
            target["epoch"] = round(float(entry["epoch"]), 3)

    return [rows[s] for s in sorted(rows)]


def _build_epoch_loss_history(log_history: List[Dict]) -> List[Dict[str, Any]]:
    """
    Per-epoch loss (last value logged inside each epoch).

    Entries at epoch 0.4 and 1.0 both belong to epoch 1, so
    fractional epochs are rounded UP rather than truncated.
    """

    train: Dict[int, float] = {}
    evaluation: Dict[int, float] = {}

    for entry in log_history:

        epoch = entry.get("epoch")

        if epoch is None:
            continue

        ep = max(1, math.ceil(float(epoch) - 1e-6))

        if "eval_loss" in entry:
            evaluation[ep] = entry["eval_loss"]

        elif "loss" in entry:
            train[ep] = entry["loss"]

    return [
        {
            "epoch": ep,
            "train_loss": round(train.get(ep, 0.0), 4),
            "eval_loss": round(evaluation.get(ep, 0.0), 4),
        }
        for ep in sorted(set(train) | set(evaluation))
    ]


# =============================================================================
# Dummy evaluation data (TEST_MODE)
# =============================================================================

_DUMMY_TOPICS = [
    "What are the common symptoms of seasonal allergies?",
    "How is type 2 diabetes usually managed?",
    "When should someone see a doctor about a persistent cough?",
    "What does a low platelet count indicate?",
    "How do statins lower cholesterol?",
    "What lifestyle changes help with high blood pressure?",
    "What is the difference between a virus and a bacterium?",
    "How is anemia diagnosed?",
    "What are typical side effects of antibiotics?",
    "How does sleep affect the immune system?",
]


def _build_dummy_evaluation(n: int = 50, seed: int = 7):
    """
    Synthetic per-sample evaluation in the exact format of
    evaluate_single_model(), run through the real analysis code so
    every dummy number on the dashboard is internally consistent.
    """

    rng = np.random.default_rng(seed)

    def clip(x):
        return np.clip(x, 0.0, 1.0)

    def r4(values):
        return [round(float(v), 4) for v in values]

    base_l = clip(rng.beta(2, 6, n))
    tuned_l = clip(base_l + rng.normal(0.22, 0.14, n))

    base_1 = clip(base_l + 0.12 + rng.normal(0, 0.04, n))
    tuned_1 = clip(tuned_l + 0.10 + rng.normal(0, 0.04, n))

    base_2 = clip(base_l * 0.55 + rng.normal(0, 0.03, n))
    tuned_2 = clip(tuned_l * 0.60 + rng.normal(0, 0.03, n))

    base_ppl = rng.lognormal(np.log(45.0), 0.35, n)
    tuned_ppl = base_ppl * rng.lognormal(np.log(0.42), 0.25, n)

    base_bs = clip(0.78 + 0.15 * base_l + rng.normal(0, 0.01, n))
    tuned_bs = clip(0.78 + 0.15 * tuned_l + rng.normal(0, 0.01, n))

    questions = [
        f"{_DUMMY_TOPICS[i % len(_DUMMY_TOPICS)]} (test question {i + 1})"
        for i in range(n)
    ]

    prompts = [
        f"### Instruction:\n{q}\n\n### Response:\n" for q in questions
    ]

    references = [
        f"Reference answer {i + 1}: a concise, accurate, domain-specific reply."
        for i in range(n)
    ]

    base_preds = [
        f"Baseline answer {i + 1}: a generic, loosely related reply."
        for i in range(n)
    ]

    tuned_preds = [
        f"Fine-tuned answer {i + 1}: a focused reply that closely follows the reference."
        for i in range(n)
    ]

    def make(preds, l, r1, r2, ppl, bs, latency):
        l, r1, r2, ppl, bs = r4(l), r4(r1), r4(r2), r4(ppl), r4(bs)

        return {
            "rouge_l": round(float(np.mean(l)), 4),
            "perplexity": round(float(np.mean(ppl)), 4),
            "rouge_1": round(float(np.mean(r1)), 4),
            "rouge_2": round(float(np.mean(r2)), 4),
            "avg_latency_s": latency,
            "predictions": preds,
            "references": references,
            "prompts": prompts,
            "per_sample": {
                "rouge_1": r1,
                "rouge_2": r2,
                "rouge_l": l,
                "perplexity": ppl,
                "bertscore_f1": bs,
            },
        }

    baseline_result = make(
        base_preds, base_l, base_1, base_2, base_ppl, base_bs, 2.41
    )

    finetuned_result = make(
        tuned_preds, tuned_l, tuned_1, tuned_2, tuned_ppl, tuned_bs, 2.46
    )

    metrics = summarise_metrics(baseline_result, finetuned_result)
    analysis = build_analysis(baseline_result, finetuned_result)

    samples = [
        {
            "input": prompts[i],
            "baseline_output": base_preds[i],
            "finetuned_output": tuned_preds[i],
            "reference": references[i],
        }
        for i in range(5)
    ]

    return metrics, analysis, samples


def _dummy_step_history() -> List[Dict[str, Any]]:
    """Synthetic step-level loss curve: 120 steps, 3 epochs, eval every 20."""

    rng = np.random.default_rng(11)

    rows = []

    for step in range(10, 130, 10):

        decay = math.exp(-step / 55)

        row = {
            "step": step,
            "epoch": round(step / 40, 3),
            "train_loss": round(
                float(0.95 + 0.95 * decay + rng.normal(0, 0.02)), 4
            ),
            "eval_loss": None,
        }

        if step % 20 == 0:
            row["eval_loss"] = round(
                float(0.92 + 0.78 * decay + rng.normal(0, 0.015)), 4
            )

        rows.append(row)

    return rows


# =============================================================================
# TEST PIPELINE
# =============================================================================

def run_test_pipeline(
    job_id: str,
    model_id: str,
    data_file_path: str,
    job_store: Dict[str, Any],
) -> None:
    """
    Safe local development pipeline.

    Runs real dataset preparation on the uploaded file so the
    train/val/test splits are genuine and row counts are accurate.

    Model training and evaluation are simulated, with ~50 synthetic
    per-sample records so every dashboard section has data.
    """

    try:

        # ── Stage 1: PREPARING ─────────────────────────────────────────

        _set_status(job_store, job_id, "preparing")

        logger.info("TEST MODE: Preparing dataset for job %s", job_id[:8])

        import data.prepare_dataset as prep_module

        prep_module.RAW_FILE = data_file_path
        prep_module.OUTPUT_DIR = f"data/processed/{job_id}/"

        prep_module.main()

        logger.info("TEST MODE: Dataset preparation complete.")

        processed_dir = f"data/processed/{job_id}/"

        train_n = _count_lines(processed_dir + "train.jsonl")
        val_n = _count_lines(processed_dir + "val.jsonl")
        test_n = _count_lines(processed_dir + "test.jsonl")

        total_n = train_n + val_n + test_n

        # ── Stage 2: TRAINING ──────────────────────────────────────────

        _set_status(
            job_store,
            job_id,
            "training",
            progress={
                "current_epoch": 1,
                "total_epochs": 3,
                "train_loss": 1.8420,
                "eval_loss": 1.6540,
                "elapsed_mins": 0.1,
            },
        )

        logger.info("TEST MODE: Simulating training (3s sleep).")

        time.sleep(3)

        # ── Stage 3: EVALUATING ────────────────────────────────────────

        _set_status(job_store, job_id, "evaluating")

        logger.info("TEST MODE: Simulating evaluation (3s sleep).")

        time.sleep(3)

        metrics, analysis, samples = _build_dummy_evaluation()

        # ── Stage 4: COMPLETE ──────────────────────────────────────────

        _set_status(
            job_store,
            job_id,
            "complete",
            results={

                "baseline": metrics["baseline"],
                "finetuned": metrics["finetuned"],
                "improvement": metrics["improvement"],

                "loss_history": [
                    {"epoch": 1, "train_loss": 1.8420, "eval_loss": 1.6540},
                    {"epoch": 2, "train_loss": 1.4210, "eval_loss": 1.3120},
                    {"epoch": 3, "train_loss": 1.1030, "eval_loss": 1.0870},
                ],

                "step_history": _dummy_step_history(),

                "dataset_stats": {
                    "train": train_n,
                    "val": val_n,
                    "test": test_n,
                    "total": total_n,
                },

                "samples": samples,

                "adapter": {
                    "size_mb": 18.4,
                    "trained_params_pct": 0.6420,
                    "training_time_mins": 0.1,
                },

                **analysis,
            },
        )

        logger.info(
            "TEST MODE: Job %s completed. Dataset: %d total (%d/%d/%d).",
            job_id[:8],
            total_n,
            train_n,
            val_n,
            test_n,
        )

    except Exception as exc:

        logger.exception(
            "TEST MODE: Pipeline failed for job %s: %s",
            job_id[:8],
            exc,
        )

        _set_status(job_store, job_id, "failed", error=str(exc))


# =============================================================================
# REAL QLoRA PIPELINE
# =============================================================================

def run_pipeline(
    job_id: str,
    model_id: str,
    data_file_path: str,
    job_store: Dict[str, Any],
) -> None:
    """
    Full AdaptEval fine-tuning pipeline.

    TEST_MODE=True:
        Runs the safe test pipeline.

    TEST_MODE=False:
        Executes the real QLoRA pipeline.

        queued → preparing → training → evaluating → complete

    Evaluation is performed sequentially to prevent multiple
    7B models from occupying the GPU simultaneously.
    """

    # ── Test mode shortcut ─────────────────────────────────────────────

    if TEST_MODE:

        run_test_pipeline(
            job_id=job_id,
            model_id=model_id,
            data_file_path=data_file_path,
            job_store=job_store,
        )

        return

    # ── Real QLoRA pipeline ────────────────────────────────────────────

    # Heavy imports are kept inside the real pipeline so TEST_MODE
    # does not require the ML stack.

    from src.load_base_model import load_base_model
    from src.tokenize_dataset import tokenize_dataset
    from src.inject_lora import inject_lora_adapters
    from src.train import run_training

    from src.evaluate import (
        compute_bertscore,
        evaluate_single_model,
        save_evaluation_results,
    )

    from src.merge_adapter import merge_and_save

    start_time = time.time()

    try:

        # ── Load configurations ───────────────────────────────────────

        lora_cfg = _load_yaml(CONFIG_LORA)["lora"]
        training_cfg = _load_yaml(CONFIG_TRAINING)["training"]
        model_cfg = _load_yaml(CONFIG_TRAINING)["model"]

        adapter_dir = os.path.join(ADAPTER_BASE, f"adapter_{job_id}")

        training_cfg["output_dir"] = f"checkpoints/{job_id}"

        # ── Stage 1: PREPARING ─────────────────────────────────────────

        _set_status(job_store, job_id, "preparing")

        import data.prepare_dataset as prep_module

        prep_module.RAW_FILE = data_file_path
        prep_module.OUTPUT_DIR = f"data/processed/{job_id}/"

        prep_module.main()

        processed_dir = f"data/processed/{job_id}/"

        training_cfg["train_file"] = processed_dir + "train.jsonl"
        training_cfg["val_file"] = processed_dir + "val.jsonl"
        training_cfg["test_file"] = processed_dir + "test.jsonl"

        # ── Load base model ────────────────────────────────────────────

        logger.info("Loading base model: %s", model_id)

        model, tokenizer = load_base_model(
            model_name=model_id,
            load_in_4bit=model_cfg.get("load_in_4bit", True),
        )

        # ── Tokenize dataset ──────────────────────────────────────────

        tokenized = tokenize_dataset(
            train_file=training_cfg["train_file"],
            val_file=training_cfg["val_file"],
            test_file=training_cfg["test_file"],
            tokenizer=tokenizer,
            max_length=training_cfg.get("max_seq_length", 512),
        )

        dataset_stats = {
            "train": len(tokenized["train"]),
            "val": len(tokenized["val"]),
            "test": len(tokenized["test"]),
            "total": (
                len(tokenized["train"])
                + len(tokenized["val"])
                + len(tokenized["test"])
            ),
        }

        logger.info(
            "Split sizes — Train: %d | Val: %d | Test: %d",
            dataset_stats["train"],
            dataset_stats["val"],
            dataset_stats["test"],
        )

        # ── Inject LoRA adapters ──────────────────────────────────────

        finetuned_model = inject_lora_adapters(
            model=model,
            lora_cfg=lora_cfg,
            load_in_4bit=model_cfg.get("load_in_4bit", True),
        )

        # ── Stage 2: TRAINING ──────────────────────────────────────────

        _set_status(
            job_store,
            job_id,
            "training",
            progress={
                "current_epoch": 0,
                "total_epochs": training_cfg["num_train_epochs"],
                "train_loss": 0.0,
                "eval_loss": 0.0,
                "elapsed_mins": 0.0,
            },
        )

        train_started = time.time()

        trainer = run_training(
            model=finetuned_model,
            tokenizer=tokenizer,
            tokenized_dataset=tokenized,
            training_cfg=training_cfg,
        )

        train_time_mins = (time.time() - train_started) / 60

        # ── Loss curves ────────────────────────────────────────────────

        log_history = trainer.state.log_history

        loss_history = _build_epoch_loss_history(log_history)
        step_history = _build_step_history(log_history)

        # Update final training progress

        if log_history:

            last_train_loss = 0.0
            last_eval_loss = 0.0

            for entry in reversed(log_history):

                if last_eval_loss == 0.0 and "eval_loss" in entry:
                    last_eval_loss = entry["eval_loss"]

                if (
                    last_train_loss == 0.0
                    and "loss" in entry
                    and "eval_loss" not in entry
                ):
                    last_train_loss = entry["loss"]

                if last_train_loss != 0.0 and last_eval_loss != 0.0:
                    break

            job_store[job_id]["progress"] = {
                "current_epoch": int(
                    trainer.state.epoch or training_cfg["num_train_epochs"]
                ),
                "total_epochs": training_cfg["num_train_epochs"],
                "train_loss": last_train_loss,
                "eval_loss": last_eval_loss,
                "elapsed_mins": (time.time() - start_time) / 60,
            }

        # ── Save LoRA adapter ──────────────────────────────────────────
        #
        # The trained model is saved as a separate LoRA adapter.
        # It is NOT merged into the base model.

        logger.info("Saving trained LoRA adapter...")

        os.makedirs(adapter_dir, exist_ok=True)

        merge_and_save(
            base_model=finetuned_model,
            finetuned_model=finetuned_model,
            tokenizer=tokenizer,
            adapter_output_dir=adapter_dir,
        )

        logger.info("LoRA adapter saved to: %s", adapter_dir)

        # ── Trainable parameter percentage ─────────────────────────────

        trainable = 0
        total = 0

        for p in finetuned_model.parameters():
            count = p.numel()
            if p.__class__.__name__ == "Params4bit":
                count *= 2      # 4-bit weights are stored packed, two per element
            total += count
            if p.requires_grad:
                trainable += count

        trained_pct = 100.0 * trainable / total if total > 0 else 0.0

        # ── Release training model ─────────────────────────────────────

        logger.info(
            "Releasing fine-tuned model from GPU before baseline evaluation..."
        )

        try:
            trainer.model = None
        except Exception:
            pass

        del trainer
        del finetuned_model
        del model

        _clear_gpu_memory()

        logger.info("GPU memory released.")

        # ── Stage 3: EVALUATING ────────────────────────────────────────

        _set_status(job_store, job_id, "evaluating")

        # ==============================================================
        # BASELINE EVALUATION
        # ==============================================================

        logger.info("Loading baseline model for evaluation...")

        baseline_model, baseline_tokenizer = load_base_model(
            model_name=model_id,
            load_in_4bit=model_cfg.get("load_in_4bit", True),
        )

        baseline_result = evaluate_single_model(
            model=baseline_model,
            tokenizer=baseline_tokenizer,
            test_dataset=tokenized["test"],
            model_label="baseline",
        )

        logger.info("Baseline evaluation complete.")

        del baseline_model
        del baseline_tokenizer

        _clear_gpu_memory()

        logger.info("Baseline model released from GPU.")

        # ==============================================================
        # FINE-TUNED MODEL EVALUATION
        #
        # Load the base model again and attach the saved LoRA adapter.
        # Only one model is present on the GPU.
        # ==============================================================

        logger.info("Loading base model for fine-tuned evaluation...")

        finetuned_base_model, finetuned_tokenizer = load_base_model(
            model_name=model_id,
            load_in_4bit=model_cfg.get("load_in_4bit", True),
        )

        from peft import PeftModel

        logger.info("Loading saved LoRA adapter from: %s", adapter_dir)

        finetuned_eval_model = PeftModel.from_pretrained(
            finetuned_base_model,
            adapter_dir,
            is_trainable=False,
        )

        finetuned_result = evaluate_single_model(
            model=finetuned_eval_model,
            tokenizer=finetuned_tokenizer,
            test_dataset=tokenized["test"],
            model_label="fine-tuned",
        )

        logger.info("Fine-tuned evaluation complete.")

        # Release evaluation model BEFORE BERTScore.

        del finetuned_eval_model
        del finetuned_base_model
        del finetuned_tokenizer

        _clear_gpu_memory()

        logger.info("Evaluation models released from GPU.")

        # ── BERTScore (optional — stays None if it fails) ──────────────

        bert_base = compute_bertscore(
            baseline_result["predictions"],
            baseline_result["references"],
        )

        bert_tuned = compute_bertscore(
            finetuned_result["predictions"],
            finetuned_result["references"],
        )

        if bert_base is not None and bert_tuned is not None:
            baseline_result["per_sample"]["bertscore_f1"] = bert_base
            finetuned_result["per_sample"]["bertscore_f1"] = bert_tuned

        _clear_gpu_memory()

        # ── Combine evaluation results + analysis ──────────────────────

        eval_dir = os.path.join("outputs", job_id)
        os.makedirs(eval_dir, exist_ok=True)

        metrics = save_evaluation_results(
            baseline_result=baseline_result,
            finetuned_result=finetuned_result,
            output_dir=eval_dir,
            metadata={
                "job_id": job_id,
                "model_id": model_id,
                "dataset_file": os.path.basename(data_file_path),
                "split_seed": prep_module.RANDOM_SEED,
                "split_ratios": prep_module.SPLIT_RATIOS,
                "dataset_stats": dataset_stats,
                "lora_config": lora_cfg,
                "training_config": {
                    k: v
                    for k, v in training_cfg.items()
                    if not k.endswith("_file") and k != "output_dir"
                },
                "load_in_4bit": model_cfg.get("load_in_4bit", True),
            },
        )

        # Keep the dataset facts (counts, category distribution, leakage
        # check) next to the metrics of this run.
        dataset_report = os.path.join(processed_dir, "dataset_report.json")

        if os.path.exists(dataset_report):
            shutil.copy(dataset_report, eval_dir)

        analysis = build_analysis(baseline_result, finetuned_result)

        # ── Adapter file size ─────────────────────────────────────────

        adapter_size_mb = sum(
            os.path.getsize(os.path.join(adapter_dir, f))
            for f in os.listdir(adapter_dir)
            if os.path.isfile(os.path.join(adapter_dir, f))
        ) / (1024 * 1024)

        training_time_mins = (time.time() - start_time) / 60

        # ── Load sample predictions ───────────────────────────────────

        samples = []

        preds_file = os.path.join(eval_dir, "sample_predictions.jsonl")

        if os.path.exists(preds_file):

            with open(preds_file, "r", encoding="utf-8") as f:
                samples = [
                    json.loads(line) for line in f if line.strip()
                ]

        # ── Stage 4: COMPLETE ──────────────────────────────────────────

        _set_status(
            job_store,
            job_id,
            "complete",
            results={
                "baseline": metrics["baseline"],
                "finetuned": metrics["finetuned"],
                "improvement": metrics["improvement"],
                "loss_history": loss_history,
                "step_history": step_history,
                "dataset_stats": dataset_stats,
                "samples": samples,
                "adapter": {
                    "size_mb": round(adapter_size_mb, 2),
                    "trained_params_pct": round(trained_pct, 4),
                    "training_time_mins": round(train_time_mins, 2),
                },
                **analysis,
            },
        )

        logger.info(
            "Pipeline complete for job %s in %.1f minutes. "
            "ROUGE-L: %.4f → %.4f | Perplexity: %.2f → %.2f",
            job_id[:8],
            training_time_mins,
            metrics["baseline"]["rouge_l"],
            metrics["finetuned"]["rouge_l"],
            metrics["baseline"]["perplexity"],
            metrics["finetuned"]["perplexity"],
        )

    except Exception as exc:

        logger.exception(
            "Pipeline failed for job %s: %s",
            job_id[:8],
            exc,
        )

        _clear_gpu_memory()

        _set_status(job_store, job_id, "failed", error=str(exc))


# =============================================================================
# Direct execution
# =============================================================================

if __name__ == "__main__":

    print(f"AdaptEval pipeline loaded. TEST_MODE = {TEST_MODE}")