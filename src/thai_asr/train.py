"""Full fine-tuning with Seq2SeqTrainer (no adapters: every Whisper weight is updated)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

from thai_asr.augment import build_augmenter
from thai_asr.config import seed_everything
from thai_asr.data import OnTheFlyCollator, build_train_dataset, encoder_input_frames
from thai_asr.modeling import load_pretrained
from thai_asr.synthetic import build_tiny_model, build_tiny_processor, synthetic_dataset

# CPU-only settings for the synthetic smoke test.
DRY_RUN_OVERRIDES: dict[str, Any] = {
    "max_steps": 2,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 1,
    "warmup_steps": 0,
    "logging_steps": 1,
    "optim": "adamw_torch",
    "bf16": False,
    "save_strategy": "no",
    "use_cpu": True,
    "dataloader_pin_memory": False,
}


def train(cfg: dict[str, Any], dry_run: bool = False, output_dir: str | Path | None = None) -> Path:
    """Fine-tune, save model + processor to ``<output_dir>/final`` and return that path."""
    seed_everything(cfg["seed"])
    targs = dict(cfg["training"])
    out = Path(output_dir or targs["output_dir"])
    targs.pop("output_dir")
    sr = cfg["data"]["sampling_rate"]

    if dry_run:
        targs.update(DRY_RUN_OVERRIDES)
        processor = build_tiny_processor(out / "tiny_tokenizer")
        model = build_tiny_model(processor, targs.get("gradient_checkpointing", False))
        train_dataset = synthetic_dataset(sr, seed=cfg["seed"])
    else:
        model, processor = load_pretrained(cfg["model"], for_training=True)
        train_dataset = build_train_dataset(cfg)

    collator = OnTheFlyCollator(
        processor=processor,
        num_frames=encoder_input_frames(model),
        sampling_rate=sr,
        feature_dtype=model.dtype,
        augmenter=build_augmenter(cfg, seed=cfg["seed"]),
    )
    args = Seq2SeqTrainingArguments(
        output_dir=str(out),
        remove_unused_columns=False,
        report_to=[],
        seed=cfg["seed"],
        **targs,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=processor,
    )
    trainer.train()

    final = out / "final"
    trainer.save_model(str(final))
    processor.save_pretrained(str(final))
    return final
