"""CPU smoke tests: random-init tiny Whisper, synthetic audio, no network, no private data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from thai_asr.augment import Augmenter, mix_background_noise, spec_augment
from thai_asr.config import load_config
from thai_asr.data import OnTheFlyCollator, encoder_input_frames
from thai_asr.inference import evaluate, predict, wavelet_denoise
from thai_asr.metrics import wer_cer
from thai_asr.synthetic import SENTENCES, build_tiny_model, build_tiny_processor, synthetic_dataset
from thai_asr.text import normalise_thai
from thai_asr.train import train

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    ROOT / "configs" / "pathumma_full_ft.yaml",
    ROOT / "configs" / "pathumma_full_ft_aug.yaml",
]


def test_collator_shapes_and_label_shift(tmp_path: Path) -> None:
    processor = build_tiny_processor(tmp_path)
    model = build_tiny_model(processor)
    frames = encoder_input_frames(model)
    collator = OnTheFlyCollator(processor=processor, num_frames=frames)
    ds = synthetic_dataset()
    batch = collator([ds[0], ds[1]])
    assert batch["input_features"].shape == (2, 80, frames)
    tok = processor.tokenizer(SENTENCES[0]).input_ids
    assert batch["decoder_input_ids"][0, 0].item() == tok[0]
    assert batch["labels"][0, 0].item() == tok[1]
    assert (batch["labels"][0] != -100).sum().item() == len(tok) - 1
    assert (batch["labels"][0] == -100).any()
    assert processor.tokenizer.convert_ids_to_tokens(tok[1]) == "<|th|>"


def test_augmenter_keeps_waveform_usable() -> None:
    cfg = load_config(CONFIGS[1])["augmentation"]
    for name in ("speed", "pitch_shift", "gaussian_noise"):
        cfg[name]["p"] = 1.0
    aug = Augmenter(cfg=cfg, sampling_rate=16_000, seed=0)
    audio = synthetic_dataset()[2]["audio"]
    out = aug(audio)
    assert out.dtype == np.float32
    assert 0.85 * len(audio) < len(out) < 1.15 * len(audio)
    assert np.isfinite(out).all()


def test_background_noise_snr() -> None:
    rng = np.random.default_rng(0)
    speech = np.ones(16_000, dtype=np.float32)
    noise = rng.standard_normal(4_000).astype(np.float32)
    mixed = mix_background_noise(speech, noise, rng, 10.0, 10.0)
    added = mixed - speech
    touched = added != 0
    snr = 10 * np.log10(1.0 / np.mean(added[touched] ** 2))
    assert touched.sum() >= 4_000
    assert abs(snr - 10.0) < 0.5


def test_spec_augment_masks_bands() -> None:
    feats = torch.ones(2, 80, 128)
    out = spec_augment(feats, np.random.default_rng(0), 1.0, 20, 1.0, 10)
    assert out.shape == feats.shape
    assert (out == 0).any()
    assert feats.min().item() == 1.0


def test_wavelet_denoise_length() -> None:
    audio = synthetic_dataset()[1]["audio"]
    assert wavelet_denoise(audio).shape == audio.shape


def test_text_and_metrics() -> None:
    assert normalise_thai("  ก\u200bข,  ค\u0e40\u0e40ง ") == "ก ข ค\u0e41ง"
    m = wer_cer(["ก ข ค ง", "จ ฉ"], ["ก ข ค ง", "จ ช"])
    assert m["wer"] == pytest.approx(100 * 1 / 6)
    assert wer_cer(["ก ข"], [""])["wer"] == pytest.approx(100.0)


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda p: p.stem)
def test_train_dry_run(config_path: Path, tmp_path: Path) -> None:
    final = train(load_config(config_path), dry_run=True, output_dir=tmp_path)
    assert (final / "config.json").exists()


def test_evaluate_and_predict_dry_run(tmp_path: Path) -> None:
    cfg = load_config(CONFIGS[0])
    metrics = evaluate(cfg, dry_run=True)
    assert set(metrics) == {"wer", "cer", "n_utterances"}
    assert metrics["n_utterances"] == len(SENTENCES)
    out = predict(cfg, dry_run=True, output_csv=tmp_path / "sub.csv")
    df = pd.read_csv(out, keep_default_na=False)
    assert list(df.columns) == ["path", "sentence"]
    assert len(df) == len(SENTENCES)
