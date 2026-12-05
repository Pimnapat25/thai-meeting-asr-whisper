"""Loading Whisper and setting it up for Thai transcription."""

from __future__ import annotations

from typing import Any

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def prepare_model(
    model: WhisperForConditionalGeneration,
    language: str,
    task: str,
    gradient_checkpointing: bool,
) -> WhisperForConditionalGeneration:
    """Drop forced decoder ids and token suppression, and fix the generation language/task."""
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    model.generation_config.language = language
    model.generation_config.task = task
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model


def load_pretrained(
    model_cfg: dict[str, Any], checkpoint: str | None = None, for_training: bool = True
) -> tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    """Load processor and model from the hub name in ``model_cfg`` or from a local checkpoint."""
    source = checkpoint or model_cfg["name"]
    processor = WhisperProcessor.from_pretrained(
        source, language=model_cfg["language"], task=model_cfg["task"]
    )
    dtype = getattr(torch, model_cfg.get("torch_dtype", "float32"))
    model = WhisperForConditionalGeneration.from_pretrained(source, torch_dtype=dtype)
    prepare_model(
        model,
        model_cfg["language"],
        model_cfg["task"],
        gradient_checkpointing=for_training and model_cfg.get("gradient_checkpointing", False),
    )
    return model, processor
