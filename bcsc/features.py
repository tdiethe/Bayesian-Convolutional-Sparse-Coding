"""Clip-level features from the Bayesian CSC posterior, plus a non-learned log-mel baseline."""

from __future__ import annotations

import time

import numpy as np

from .model import BayesianCSC, Posterior


def encode(model: BayesianCSC, specs: list[np.ndarray], max_frames: int = 16000, chunk: int = 3000,
           verbose: bool = True, **infer_kw) -> list[dict]:
    """Posterior summaries for each spectrogram, batching clips (or chunks) of similar length.

    Clips longer than ``chunk`` frames are encoded as independent consecutive chunks (the FFT
    operators cost O(K C P) memory, so this bounds memory for hour-long recordings); atoms
    straddling a chunk boundary are not represented.  Returns per clip: ``Ez2`` (K, T) posterior
    energy E[z^2], ``pip`` (K, T) inclusion probabilities, ``beta`` (noise precision, frame-weighted
    over chunks) and ``n`` (frames), with T = n - L + 1.
    """
    L = model.L
    pieces = []  # (clip index, start frame, spectrogram piece)
    for i, s in enumerate(specs):
        if s.shape[1] < L + 1:
            s = np.pad(s, ((0, 0), (0, L + 1 - s.shape[1])))
        for t0 in range(0, s.shape[1], chunk):
            piece = s[:, t0 : t0 + chunk]
            if piece.shape[1] >= L or t0 == 0:
                pieces.append((i, t0, piece))
    order = np.argsort([p[2].shape[1] for p in pieces], kind="stable")
    n = [max(s.shape[1], L + 1) for s in specs]
    out = [dict(Ez2=np.zeros((model.K, n[i] - L + 1), np.float32), pip=np.zeros((model.K, n[i] - L + 1), np.float32),
                beta=0.0, n=n[i]) for i in range(len(specs))]
    i, t0 = 0, time.time()
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * pieces[order[j]][2].shape[1] <= max_frames:
            j += 1
        idx = order[i:j]
        post: Posterior = model.infer([pieces[k][2] for k in idx], **infer_kw)
        for b, k in enumerate(idx):
            c, start, piece = pieces[k]
            T = piece.shape[1] - L + 1
            mu, s = post.mu[b, :, :T], post.s[b, :, :T]
            out[c]["Ez2"][:, start : start + T] = mu**2 + s
            out[c]["pip"][:, start : start + T] = post.pip[b, :, :T]
            out[c]["beta"] += float(post.beta[b]) * piece.shape[1] / out[c]["n"]
        if verbose and (j * 10 // len(order) > i * 10 // len(order)):
            print(f"  encoded {j}/{len(order)} pieces  ({time.time() - t0:.0f}s)", flush=True)
        i = j
    return out


def pool(code: dict, t0: int = 0, t1: int | None = None) -> np.ndarray:
    """Per-atom summaries over frames [t0, t1): log energy rate, activation rate, log peak energy."""
    E, P = code["Ez2"][:, t0:t1], code["pip"][:, t0:t1]
    n = max(E.shape[1], 1)
    return np.concatenate([
        np.log(1e-3 + E.sum(axis=1) / n),
        P.sum(axis=1) / n * 100.0,  # expected activations per second (10 ms frames)
        np.log(1e-3 + E.max(axis=1, initial=0.0)),
    ]).astype(np.float32)


def windows(code: dict, win: int, hop: int | None = None) -> np.ndarray:
    """Pooled features over sliding windows of ``win`` code frames (at least one window)."""
    T = code["Ez2"].shape[1]
    hop = hop or max(1, win // 2)
    starts = range(0, max(T - win, 0) + 1, hop)
    return np.stack([pool(code, s, s + win) for s in starts])


def logmel_stats(S: np.ndarray, t0: int = 0, t1: int | None = None) -> np.ndarray:
    """Baseline: per-band mean, std and max of the (background-subtracted) log-mel spectrogram."""
    S = S[:, t0:t1]
    return np.concatenate([S.mean(axis=1), S.std(axis=1), S.max(axis=1)]).astype(np.float32)


def logmel_windows(S: np.ndarray, win: int, hop: int | None = None) -> np.ndarray:
    T = S.shape[1]
    hop = hop or max(1, win // 2)
    return np.stack([logmel_stats(S, s, s + win) for s in range(0, max(T - win, 0) + 1, hop)])


class Standardizer:
    def fit(self, F: np.ndarray) -> "Standardizer":
        self.mu, self.sd = F.mean(axis=0), F.std(axis=0) + 1e-6
        return self

    def __call__(self, F: np.ndarray) -> np.ndarray:
        return (F - self.mu) / self.sd
