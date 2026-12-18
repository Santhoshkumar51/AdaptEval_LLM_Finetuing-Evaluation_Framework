
"""
Loads a pretrained causal LM and its tokenizer from Hugging Face Hub.
Supports 4-bit NF4 quantization (QLoRA) for GPU-based loading.
"""

import logging
from typing import Tuple, Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)


def build_bnb_config(
    load_in_4bit: bool
) -> Optional[BitsAndBytesConfig]:

    if not load_in_4bit:
        return None

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def load_base_model(
    model_name: str,
    load_in_4bit: bool = True,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:

    if not model_name or not model_name.strip():
        raise ValueError(
            "model_name must be a non-empty Hugging Face model ID."
        )

    if load_in_4bit and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for 4-bit bitsandbytes model loading."
        )

    logger.info("Loading tokenizer for: %s", model_name)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(
            "pad_token not found. Using eos_token: %s",
            tokenizer.eos_token,
        )

    bnb_config = build_bnb_config(load_in_4bit)

    if load_in_4bit:
        gpu_id = torch.cuda.current_device()

        free_memory, total_memory = torch.cuda.mem_get_info(gpu_id)

        logger.info(
            "GPU: %s | Free VRAM: %.2f GB / %.2f GB",
            torch.cuda.get_device_name(gpu_id),
            free_memory / (1024 ** 3),
            total_memory / (1024 ** 3),
        )

        # Keep the entire quantized model on the GPU.
        device_map = {"": gpu_id}

    else:
        device_map = "auto"

    logger.info(
        "Loading model: %s | 4-bit quantization: %s",
        model_name,
        load_in_4bit,
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map=device_map,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()

        raise RuntimeError(
            "Insufficient GPU memory to load the model. "
            "Close GPU-intensive applications or use a smaller model "
            "or a GPU with more VRAM."
        ) from exc

    model.config.use_cache = False
    model.config.pretraining_tp = 1

    logger.info(
        "Model loaded successfully. Parameters: %s",
        f"{model.num_parameters():,}",
    )

    return model, tokenizer
