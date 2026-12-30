"""Audio front end: waveform -> log-mel spectrogram -> background removal.

Sparse coding is applied to the spectrogram rather than the raw waveform: a spectro-temporal
atom spanning 64 mel bands x ~0.3 s replaces hundreds of waveform atoms (one per phase/pitch),
so the model is orders of magnitude cheaper and the codes are shift-invariant in time only.

Background removal is a separate step (``remove_background``) so a raw log-mel cache can serve
every variant:

* ``"median"`` (default): subtract the per-band median and clip the lower tail at ``-floor``.
  Background fluctuates symmetrically around 0, which suits the Gaussian noise model; calls stand
  out as positive excursions; zero padding means "background level".
* ``"median_rect"``: subtract the per-band median and rectify (the original front end).  Half of
  all background bins stay positive, so the noise is biased and one-sided.
* ``"pcen"``: per-channel energy normalisation (Wang et al., 2017) instead of the log, computed from the
  cached log power (mel magnitude = exp(S / 2)), then minus the per-band median. PCEN divides each band by
  a smoothed (0.4 s) running estimate of its own level before a root compression. That is an adaptive gain,
  so stationary background and slow level changes map to ~0 while onsets stand out.
* ``"none"``: raw natural-log power.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly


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
    background: str = "none"  # see remove_background; raw log-mel by default (cache-friendly)
    floor: float = 3.0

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
        return remove_background(S, self.background, self.floor)


def pcen(S: np.ndarray, time_constant: float = 0.4, gain: float = 0.98, bias: float = 2.0, power: float = 0.5,
         eps: float = 1e-6, hop_seconds: float = 0.01, scale: float = 2.0**31) -> np.ndarray:
    """PCEN of a natural-log mel *power* spectrogram (n_mels, frames).

    Parameters and conventions follow librosa.pcen: the input is the mel magnitude of audio scaled to the
    int32 range (``scale``), smoothed by a first-order IIR filter with the given time constant, started in
    steady state on the first frame:  M = smooth(E),  PCEN = (E / (eps + M)^gain + bias)^power - bias^power.
    """
    E = np.exp(0.5 * S.astype(np.float64)) * scale
    t = time_constant / hop_seconds
    b = (np.sqrt(1.0 + 4.0 * t**2) - 1.0) / (2.0 * t**2)
    M, _ = lfilter([b], [1.0, b - 1.0], E, axis=1, zi=(1.0 - b) * E[:, :1])
    smooth = np.exp(-gain * (np.log(eps) + np.log1p(M / eps)))  # (eps + M)^-gain, stable for large M
    return ((E * smooth + bias) ** power - bias**power).astype(np.float32)


def remove_background(S: np.ndarray, mode: str = "median", floor: float = 3.0) -> np.ndarray:
    """Per-band background removal of a natural-log mel spectrogram (see module docstring)."""
    if mode == "none":
        return S.astype(np.float32)
    if mode == "pcen":
        P = pcen(S)
        return (P - np.median(P, axis=1, keepdims=True)).astype(np.float32)
    S = S - np.median(S, axis=1, keepdims=True)
    if mode == "median":
        return np.maximum(S, -floor).astype(np.float32)
    if mode == "median_rect":
        return np.maximum(S, 0.0).astype(np.float32)
    raise ValueError(f"unknown background mode {mode!r}")
