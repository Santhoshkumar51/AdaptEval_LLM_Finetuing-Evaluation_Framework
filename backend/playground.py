"""
Prompt playground: base model + saved LoRA adapter, loaded once and cached.

- The baseline answer comes from the SAME loaded model with the adapter
  switched off (PeftModel.disable_adapter()), so only one 7B model is on GPU.
- One job's model is cached at a time; a different job unloads the previous.
- A lock serialises GPU use; a watchdog unloads the model after idle time.
"""

import logging
import os
import threading
import time
from typing import Any, Dict, Optional
import re

import yaml


logger = logging.getLogger(__name__)


ADAPTER_BASE = "adapters"
CONFIG_TRAINING = "configs/training_config.yaml"

IDLE_TIMEOUT_S = 600          # unload after 10 idle minutes
WATCHDOG_INTERVAL_S = 30
LOCK_WAIT_S = 1.0             # busy → fail fast instead of queueing

# Must match the training and evaluation prompt: it ends with a newline.
PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"


class PlaygroundBusy(RuntimeError):
    """Another playground request holds the GPU."""


_lock = threading.Lock()

_state: Dict[str, Any] = {
    "job_id": None,
    "model": None,
    "tokenizer": None,
    "last_used": 0.0,
}

_watchdog_thread: Optional[threading.Thread] = None


# ── Load / unload ─────────────────────────────────────────────────────────────

def _load_in_4bit() -> bool:
    try:
        with open(CONFIG_TRAINING, "r", encoding="utf-8") as f:
            return bool(yaml.safe_load(f)["model"].get("load_in_4bit", True))
    except Exception:
        return True


def _unload_locked() -> None:
    """Free the cached model. Caller must hold _lock."""

    if _state["model"] is None:
        return

    logger.info("Playground: unloading model for job %s", _state["job_id"])

    _state.update(job_id=None, model=None, tokenizer=None)

    import gc
    import torch

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_locked(job_id: str, model_id: str) -> None:
    """Load base model + adapter. Caller must hold _lock."""

    adapter_dir = os.path.join(ADAPTER_BASE, f"adapter_{job_id}")

    if not os.path.isdir(adapter_dir):
        raise FileNotFoundError(
            f"Adapter for job '{job_id}' was not found on disk."
        )

    from peft import PeftModel
    from src.load_base_model import load_base_model

    logger.info("Playground: loading %s + adapter %s", model_id, adapter_dir)

    base_model, tokenizer = load_base_model(
        model_name=model_id,
        load_in_4bit=_load_in_4bit(),
    )

    model = PeftModel.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=False,
    )

    model.eval()
    model.config.use_cache = True      # faster interactive generation

    _state.update(
        job_id=job_id,
        model=model,
        tokenizer=tokenizer,
        last_used=time.time(),
    )


def _watchdog() -> None:

    while True:

        time.sleep(WATCHDOG_INTERVAL_S)

        if _state["model"] is None:
            continue

        if time.time() - _state["last_used"] < IDLE_TIMEOUT_S:
            continue

        if _lock.acquire(blocking=False):
            try:
                idle = time.time() - _state["last_used"]
                if _state["model"] is not None and idle >= IDLE_TIMEOUT_S:
                    _unload_locked()
            finally:
                _lock.release()


def _start_watchdog() -> None:

    global _watchdog_thread

    if _watchdog_thread is None or not _watchdog_thread.is_alive():
        _watchdog_thread = threading.Thread(
            target=_watchdog,
            name="playground-watchdog",
            daemon=True,
        )
        _watchdog_thread.start()


# ── Generation ────────────────────────────────────────────────────────────────

def _generate(model, tokenizer, prompt: str, max_new_tokens: int):

    import torch

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(model.device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    started = time.perf_counter()

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - started

    text = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()

    text = re.split(r"###\s*(?:Instruction|Response)", text)[0].strip()
    return text, elapsed


def generate_comparison(
    job_id: str,
    model_id: str,
    prompt: str,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """Answer one prompt with the baseline (adapter off) and fine-tuned model."""

    if not _lock.acquire(timeout=LOCK_WAIT_S):
        raise PlaygroundBusy(
            "The playground is busy (loading or generating). "
            "Try again in a moment."
        )

    try:

        if _state["job_id"] != job_id:
            _unload_locked()
            _load_locked(job_id, model_id)

        _start_watchdog()

        model = _state["model"]
        tokenizer = _state["tokenizer"]

        full_prompt = PROMPT_TEMPLATE.format(instruction=prompt)

        with model.disable_adapter():
            base_text, base_time = _generate(
                model, tokenizer, full_prompt, max_new_tokens
            )

        tuned_text, tuned_time = _generate(
            model, tokenizer, full_prompt, max_new_tokens
        )

        _state["last_used"] = time.time()

        return {
            "prompt": prompt,
            "baseline_output": base_text,
            "finetuned_output": tuned_text,
            "baseline_latency_s": round(base_time, 2),
            "finetuned_latency_s": round(tuned_time, 2),
        }

    finally:
        _lock.release()