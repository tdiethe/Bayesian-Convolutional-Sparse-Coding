"""Audio front end: waveform -> background-subtracted log-mel spectrogram.

Sparse coding is applied to the spectrogram rather than the raw waveform: a spectro-temporal
atom spanning 64 mel bands x ~0.3 s replaces hundreds of waveform atoms (one per phase/pitch),
so the model is orders of magnitude cheaper and the codes are shift-invariant in time only.
Per-band median subtraction followed by rectification removes the stationary background, so
the input is genuinely sparse (silence -> 0), which is the regime sparse coding assumes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return y.mean(axis=1), sr


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    lo, ce, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    fb = np.maximum(0.0, np.minimum((freqs - lo) / (ce - lo), (hi - freqs) / (hi - ce)))
    return (fb * (2.0 / (hi - lo))).astype(np.float32)  # Slaney-style area normalisation


@dataclass(frozen=True)
class LogMel:
    sr: int = 24000
    n_fft: int = 1024
    hop: int = 240  # 10 ms
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 12000.0
    background: str = "median"  # "median" (subtract per-band median, rectify) or "none"

    @cached_property
    def fb(self) -> np.ndarray:
        return mel_filterbank(self.sr, self.n_fft, self.n_mels, self.fmin, self.fmax)

    def __call__(self, y: np.ndarray, sr: int) -> np.ndarray:
        if sr != self.sr:
            g = np.gcd(int(sr), self.sr)
            y = resample_poly(y, self.sr // g, int(sr) // g).astype(np.float32)
        if len(y) < self.n_fft:
            y = np.pad(y, (0, self.n_fft - len(y)))
        frames = np.lib.stride_tricks.sliding_window_view(y, self.n_fft)[:: self.hop]
        spec = np.abs(np.fft.rfft(frames * np.hanning(self.n_fft).astype(np.float32), axis=1)) ** 2
        S = np.log(self.fb @ spec.T + 1e-10)  # (n_mels, frames), natural-log power
        if self.background == "median":
            S = np.maximum(S - np.median(S, axis=1, keepdims=True), 0.0)
        return S.astype(np.float32)
