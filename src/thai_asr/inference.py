"""Batch transcription, optional wavelet denoising, dev evaluation and submission writing."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pywt
import torch
from torch.utils.data import Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from thai_asr.config import seed_everything
from thai_asr.data import build_split_dataset, encoder_input_frames, extract_features
from thai_asr.metrics import wer_cer
from thai_asr.modeling import load_pretrained
from thai_asr.synthetic import build_tiny_model, build_tiny_processor, synthetic_dataset
from thai_asr.text import normalise_thai


def wavelet_denoise(audio: np.ndarray, wavelet: str = "db8", level: int = 4) -> np.ndarray:
    """Soft-threshold the detail coefficients with the universal threshold.

    The noise level is estimated from the finest detail band (median absolute value / 0.6745).
    """
    coeffs = pywt.wavedec(audio, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thresh = sigma * np.sqrt(2 * np.log(len(audio)))
    coeffs = [coeffs[0]] + [pywt.threshold(c, thresh, mode="soft") for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet)[: len(audio)].astype(np.float32)


def transcribe(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    dataset: Dataset,
    opts: dict[str, Any],
    sampling_rate: int,
) -> list[str]:
    """Greedy/beam decode every item of ``dataset`` (items have an ``audio`` array)."""
    model.eval()
    device = next(model.parameters()).device
    num_frames = encoder_input_frames(model)
    lang = model.generation_config.language
    task = model.generation_config.task
    preds: list[str] = []
    for start in range(0, len(dataset), opts["batch_size"]):
        stop = min(start + opts["batch_size"], len(dataset))
        arrays = [dataset[i]["audio"] for i in range(start, stop)]
        if opts.get("wavelet_denoise", False):
            arrays = [wavelet_denoise(a) for a in arrays]
        feats = extract_features(processor, arrays, sampling_rate, num_frames, model.dtype)
        with torch.inference_mode():
            ids = model.generate(
                input_features=feats.to(device),
                language=lang,
                task=task,
                num_beams=opts["num_beams"],
                max_new_tokens=opts["max_new_tokens"],
            )
        preds.extend(t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True))
    return preds


def _load(cfg: dict[str, Any], checkpoint: str, workdir: Path, dry_run: bool):
    if dry_run:
        processor = build_tiny_processor(workdir / "tiny_tokenizer")
        return build_tiny_model(processor), processor
    model, processor = load_pretrained(cfg["model"], checkpoint=checkpoint, for_training=False)
    return model.to("cuda" if torch.cuda.is_available() else "cpu"), processor


def evaluate(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, float]:
    """Transcribe the evaluation split and return WER/CER (percent)."""
    seed_everything(cfg["seed"])
    opts = dict(cfg["evaluation"])
    sr = cfg["data"]["sampling_rate"]
    with tempfile.TemporaryDirectory() as tmp:
        if dry_run:
            opts["max_new_tokens"] = 8
        model, processor = _load(cfg, opts["checkpoint"], Path(tmp), dry_run)
        dataset = synthetic_dataset(sr) if dry_run else build_split_dataset(cfg, opts["split"])
        preds = transcribe(model, processor, dataset, opts, sr)
    refs = [dataset[i]["sentence"] for i in range(len(dataset))]
    if opts.get("normalise_text", False):
        refs = [normalise_thai(r) for r in refs]
        preds = [normalise_thai(p) for p in preds]
    return wer_cer(refs, preds, thai_retokenise=opts.get("thai_retokenise", False))


def predict(
    cfg: dict[str, Any], dry_run: bool = False, output_csv: str | Path | None = None
) -> Path:
    """Transcribe the prediction split and write a ``path,sentence`` CSV."""
    seed_everything(cfg["seed"])
    opts = dict(cfg["prediction"])
    sr = cfg["data"]["sampling_rate"]
    out = Path(output_csv or opts["output_csv"])
    with tempfile.TemporaryDirectory() as tmp:
        if dry_run:
            opts["max_new_tokens"] = 8
        model, processor = _load(cfg, opts["checkpoint"], Path(tmp), dry_run)
        if dry_run:
            dataset = synthetic_dataset(sr)
            paths = [f"synthetic-{i:05d}.wav" for i in range(len(dataset))]
        else:
            dataset = build_split_dataset(cfg, opts["split"])
            paths = dataset.paths
        preds = transcribe(model, processor, dataset, opts, sr)
    if opts.get("normalise_text", False):
        preds = [normalise_thai(p) for p in preds]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": paths, "sentence": preds}).to_csv(out, index=False)
    return out


def save_metrics(metrics: dict[str, float], path: str | Path) -> None:
    """Write metrics as JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
