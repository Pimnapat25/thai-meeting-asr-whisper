"""Waveform and log-mel augmentation applied on the fly in the training collator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch


def add_gaussian_noise(audio: np.ndarray, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Add white noise with a fixed standard deviation (waveform is in [-1, 1])."""
    return audio + rng.standard_normal(len(audio)).astype(audio.dtype) * scale


def speed_perturb(
    audio: np.ndarray, rng: np.random.Generator, sr: int, min_factor: float, max_factor: float
) -> np.ndarray:
    """Resample so the clip plays faster or slower (tempo and pitch change together)."""
    factor = rng.uniform(min_factor, max_factor)
    return librosa.resample(audio, orig_sr=round(sr * factor), target_sr=sr)


def pitch_shift(
    audio: np.ndarray, rng: np.random.Generator, sr: int, max_semitones: int
) -> np.ndarray:
    """Shift pitch by a whole number of semitones in [-max_semitones, max_semitones]."""
    steps = int(rng.integers(-max_semitones, max_semitones + 1))
    if steps == 0:
        return audio
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=steps)


def mix_background_noise(
    audio: np.ndarray,
    noise: np.ndarray,
    rng: np.random.Generator,
    min_snr_db: float,
    max_snr_db: float,
) -> np.ndarray:
    """Mix a noise clip into a random 25-100% span of the speech at a random SNR."""
    n = len(audio)
    span = int(rng.integers(max(1, n // 4), n + 1))
    start = int(rng.integers(0, n - span + 1))
    if len(noise) < span:
        noise = np.tile(noise, int(np.ceil(span / len(noise))))
    offset = int(rng.integers(0, len(noise) - span + 1))
    noise_seg = noise[offset : offset + span].astype(np.float32)
    speech_seg = audio[start : start + span]
    snr_db = rng.uniform(min_snr_db, max_snr_db)
    speech_power = float(np.mean(speech_seg**2))
    noise_power = float(np.mean(noise_seg**2)) + 1e-9
    gain = np.sqrt(speech_power / (10 ** (snr_db / 10)) / noise_power)
    out = audio.copy()
    out[start : start + span] += gain * noise_seg
    return out


def spec_augment(
    features: torch.Tensor,
    rng: np.random.Generator,
    p_time: float,
    max_time_width: int,
    p_freq: float,
    max_freq_width: int,
) -> torch.Tensor:
    """Zero one random time band and one random mel band per example. Shape (B, mels, frames)."""
    features = features.clone()
    _, n_mels, n_frames = features.shape
    for i in range(features.shape[0]):
        if rng.random() < p_time:
            width = int(rng.integers(0, max_time_width + 1))
            if width < n_frames:
                t0 = int(rng.integers(0, n_frames - width + 1))
                features[i, :, t0 : t0 + width] = 0
        if rng.random() < p_freq:
            width = int(rng.integers(0, max_freq_width + 1))
            if width < n_mels:
                f0 = int(rng.integers(0, n_mels - width + 1))
                features[i, f0 : f0 + width, :] = 0
    return features


def load_noise_clips(noise_dir: str | Path, sr: int) -> list[np.ndarray]:
    """Load every .wav/.flac/.mp3 file in a folder as mono float32 at ``sr``."""
    clips = []
    for path in sorted(Path(noise_dir).iterdir()):
        if path.suffix.lower() in {".wav", ".flac", ".mp3"}:
            clip, _ = librosa.load(path, sr=sr, mono=True)
            clips.append(clip.astype(np.float32))
    if not clips:
        raise FileNotFoundError(f"No audio files in {noise_dir}")
    return clips


@dataclass
class Augmenter:
    """Random waveform augmentation driven by the ``augmentation`` config section."""

    cfg: dict[str, Any]
    sampling_rate: int
    seed: int
    noise_clips: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def _p(self, name: str) -> float:
        return float(self.cfg.get(name, {}).get("p", 0.0))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        sr, rng = self.sampling_rate, self.rng
        if rng.random() < self._p("speed"):
            c = self.cfg["speed"]
            audio = speed_perturb(audio, rng, sr, c["min_factor"], c["max_factor"])
        if rng.random() < self._p("pitch_shift"):
            audio = pitch_shift(audio, rng, sr, self.cfg["pitch_shift"]["max_semitones"])
        if rng.random() < self._p("gaussian_noise"):
            audio = add_gaussian_noise(audio, rng, self.cfg["gaussian_noise"]["scale"])
        if self.noise_clips and rng.random() < self._p("background_noise"):
            c = self.cfg["background_noise"]
            noise = self.noise_clips[int(rng.integers(len(self.noise_clips)))]
            audio = mix_background_noise(audio, noise, rng, c["min_snr_db"], c["max_snr_db"])
        return audio.astype(np.float32)

    def spec(self, features: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment-style masks if configured; otherwise return features unchanged."""
        c = self.cfg.get("spec_augment")
        if not c:
            return features
        return spec_augment(
            features, self.rng, c["p_time"], c["max_time_width"], c["p_freq"], c["max_freq_width"]
        )


def build_augmenter(cfg: dict[str, Any], seed: int) -> Augmenter | None:
    """Return an Augmenter from the full config, or None when augmentation is disabled."""
    aug = cfg.get("augmentation", {})
    if not aug.get("enabled", False):
        return None
    sr = cfg["data"]["sampling_rate"]
    noise_dir = aug.get("background_noise", {}).get("noise_dir")
    clips = load_noise_clips(noise_dir, sr) if noise_dir else []
    return Augmenter(cfg=aug, sampling_rate=sr, seed=seed, noise_clips=clips)
