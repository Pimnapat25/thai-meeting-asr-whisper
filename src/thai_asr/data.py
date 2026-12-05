"""Datasets and the on-the-fly collator (raw audio in, log-mel features + labels out)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from thai_asr.augment import Augmenter


class AudioTextDataset(Dataset):
    """Utterances listed in a ``path,sentence`` CSV; audio is decoded lazily per item."""

    def __init__(self, csv_path: str | Path, audio_dir: str | Path, sampling_rate: int) -> None:
        df = pd.read_csv(csv_path)
        self.paths = df["path"].astype(str).tolist()
        sentences = df["sentence"] if "sentence" in df.columns else pd.Series([""] * len(df))
        self.sentences = sentences.fillna("").astype(str).tolist()
        self.audio_dir = Path(audio_dir)
        self.sampling_rate = sampling_rate

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        audio, _ = librosa.load(self.audio_dir / self.paths[idx], sr=self.sampling_rate, mono=True)
        return {"audio": audio.astype(np.float32), "sentence": self.sentences[idx]}


class ArrayTextDataset(Dataset):
    """In-memory waveforms and sentences (used for the synthetic dry run)."""

    def __init__(self, arrays: list[np.ndarray], sentences: list[str]) -> None:
        self.arrays = arrays
        self.sentences = sentences

    def __len__(self) -> int:
        return len(self.arrays)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {"audio": self.arrays[idx], "sentence": self.sentences[idx]}


def build_split_dataset(cfg: dict[str, Any], split: str) -> AudioTextDataset:
    """Dataset for one named split from ``cfg['data']['splits']``."""
    s = cfg["data"]["splits"][split]
    return AudioTextDataset(s["csv"], s["audio_dir"], cfg["data"]["sampling_rate"])


def build_train_dataset(cfg: dict[str, Any]) -> Dataset:
    """Concatenate the splits named in ``cfg['data']['train_splits']`` (train, or train+dev)."""
    parts = [build_split_dataset(cfg, s) for s in cfg["data"]["train_splits"]]
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


def encoder_input_frames(model: WhisperForConditionalGeneration) -> int:
    """Number of mel frames the encoder expects (3000 for every released Whisper size)."""
    enc = model.model.encoder
    return model.config.max_source_positions * enc.conv1.stride[0] * enc.conv2.stride[0]


def extract_features(
    processor: WhisperProcessor,
    arrays: list[np.ndarray],
    sampling_rate: int,
    num_frames: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Log-mel features padded with zeros or cut to exactly ``num_frames``. Shape (B, mels, T)."""
    feats = processor.feature_extractor(
        arrays, sampling_rate=sampling_rate, padding="longest", return_tensors="pt"
    ).input_features
    t = feats.shape[-1]
    if t < num_frames:
        feats = torch.nn.functional.pad(feats, (0, num_frames - t))
    else:
        feats = feats[:, :, :num_frames]
    return feats.to(dtype)


@dataclass
class OnTheFlyCollator:
    """Build a training batch from raw audio.

    Features are computed per batch instead of being cached for the whole corpus, so a
    23k-utterance training set never sits in memory as 3000-frame tensors. Labels are the
    tokenizer output with the Whisper prefix (<|startoftranscript|><|th|><|transcribe|>
    <|notimestamps|>): decoder inputs drop the last token, labels drop the first, and padded
    positions are set to -100.
    """

    processor: WhisperProcessor
    num_frames: int
    sampling_rate: int = 16_000
    feature_dtype: torch.dtype = torch.float32
    augmenter: Augmenter | None = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        arrays = [f["audio"] for f in features]
        if self.augmenter is not None:
            arrays = [self.augmenter(a) for a in arrays]
        feats = extract_features(
            self.processor, arrays, self.sampling_rate, self.num_frames, torch.float32
        )
        if self.augmenter is not None:
            feats = self.augmenter.spec(feats)
        tok = self.processor.tokenizer(
            [f["sentence"] for f in features], padding=True, return_tensors="pt"
        )
        decoder_input_ids = tok.input_ids[:, :-1].contiguous()
        labels = tok.input_ids[:, 1:].masked_fill(tok.attention_mask[:, 1:].ne(1), -100)
        return {
            "input_features": feats.to(self.feature_dtype),
            "decoder_input_ids": decoder_input_ids,
            "labels": labels,
        }
