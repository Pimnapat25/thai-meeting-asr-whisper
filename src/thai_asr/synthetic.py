"""Tiny random-init Whisper, a byte-level tokenizer and fake audio for offline dry runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from transformers import (
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)
from transformers.models.whisper.tokenization_whisper import LANGUAGES, bytes_to_unicode

from thai_asr.data import ArrayTextDataset
from thai_asr.modeling import prepare_model

SENTENCES = [
    "สวัสดี ครับ ทุก คน",
    "วัน นี้ เรา จะ คุย เรื่อง MEETING",
    "ขอบคุณ มาก ค่ะ",
    "เสียง ไม่ ค่อย ชัด เลย",
]
# Same order as the real Whisper vocabulary: the tokenizer finds a language token at
# <|startoftranscript|> + 1 + its index in LANGUAGES.
_SPECIAL = [
    "<|endoftext|>",
    "<|startoftranscript|>",
    *[f"<|{code}|>" for code in LANGUAGES],
    "<|translate|>",
    "<|transcribe|>",
    "<|startofprev|>",
    "<|nocaptions|>",
    "<|notimestamps|>",
]


def build_tiny_processor(workdir: str | Path) -> WhisperProcessor:
    """Whisper processor with a 256-symbol byte vocabulary plus Whisper's special tokens."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    vocab = {ch: i for i, ch in enumerate(bytes_to_unicode().values())}
    for tok in _SPECIAL:
        vocab[tok] = len(vocab)
    (workdir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (workdir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = WhisperTokenizer(
        vocab_file=str(workdir / "vocab.json"),
        merges_file=str(workdir / "merges.txt"),
        pad_token="<|endoftext|>",
        additional_special_tokens=_SPECIAL[1:],
        language="thai",
        task="transcribe",
        predict_timestamps=False,
    )
    feature_extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=16_000)
    return WhisperProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)


def build_tiny_model(
    processor: WhisperProcessor, gradient_checkpointing: bool = False
) -> WhisperForConditionalGeneration:
    """Random-init 1+1 layer Whisper whose encoder takes 128 mel frames (1.28 s)."""
    tok = processor.tokenizer
    ids = {t: tok.convert_tokens_to_ids(t) for t in _SPECIAL}
    eot, sot = ids["<|endoftext|>"], ids["<|startoftranscript|>"]
    config = WhisperConfig(
        vocab_size=len(tok),
        num_mel_bins=80,
        d_model=64,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_source_positions=64,
        max_target_positions=128,
        pad_token_id=eot,
        bos_token_id=eot,
        eos_token_id=eot,
        decoder_start_token_id=sot,
        begin_suppress_tokens=None,
        suppress_tokens=None,
    )
    model = WhisperForConditionalGeneration(config)
    gen = model.generation_config
    gen.decoder_start_token_id = sot
    gen.eos_token_id = eot
    gen.pad_token_id = eot
    gen.is_multilingual = True
    gen.lang_to_id = {"<|th|>": ids["<|th|>"]}
    gen.task_to_id = {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}
    gen.no_timestamps_token_id = ids["<|notimestamps|>"]
    gen.begin_suppress_tokens = None
    gen.max_length = 128
    return prepare_model(model, "thai", "transcribe", gradient_checkpointing)


def synthetic_dataset(sampling_rate: int = 16_000, seed: int = 0) -> ArrayTextDataset:
    """Four 0.6-1.2 s clips of a sine tone plus noise, paired with fake Thai sentences."""
    rng = np.random.default_rng(seed)
    arrays = []
    for i in range(len(SENTENCES)):
        n = int(sampling_rate * (0.6 + 0.2 * i))
        t = np.arange(n) / sampling_rate
        tone = 0.3 * np.sin(2 * np.pi * (220 + 110 * i) * t)
        arrays.append((tone + 0.01 * rng.standard_normal(n)).astype(np.float32))
    return ArrayTextDataset(arrays, list(SENTENCES))
