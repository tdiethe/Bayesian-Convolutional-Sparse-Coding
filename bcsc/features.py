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
    over chunks) and ``n`` (frames), with T = n - L_min + 1 (shortest atom; for longer atoms the last
    L_k - L_min positions are invalid and hold zeros).
    """
    L = model.min_len
    Lmax = model.L  # clips shorter than the longest atom are zero-padded so every atom fits
    pieces = []  # (clip index, start frame, spectrogram piece)
    for i, s in enumerate(specs):
        if s.shape[1] < Lmax + 1:
            s = np.pad(s, ((0, 0), (0, Lmax + 1 - s.shape[1])))
        for t0 in range(0, s.shape[1], chunk):
            piece = s[:, t0 : t0 + chunk]
            if piece.shape[1] >= Lmax or t0 == 0:
                pieces.append((i, t0, piece))
    order = np.argsort([p[2].shape[1] for p in pieces], kind="stable")
    n = [max(s.shape[1], Lmax + 1) for s in specs]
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


def pool(code: dict, t0: int = 0, t1: int | None = None, floors: tuple[float, float] = (1e-3, 1e-3)) -> np.ndarray:
    """Per-atom summaries over frames [t0, t1): log energy rate, activation rate, log peak energy.

    ``floors`` are added to the mean and the peak energy before the log.  The tiny default makes a nearly silent
    atom look very different from a silent one, which is mostly noise: same-source matching uses larger floors
    (``benchmarks.beans_next.matching``).
    """
    E, P = code["Ez2"][:, t0:t1], code["pip"][:, t0:t1]
    n = max(E.shape[1], 1)
    return np.concatenate([
        np.log(floors[0] + E.sum(axis=1) / n),
        P.sum(axis=1) / n * 100.0,  # expected activations per second (10 ms frames)
        np.log(floors[1] + E.max(axis=1, initial=0.0)),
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


def band_correlations(S: np.ndarray, bands: int = 16, lags: tuple[int, ...] = (0, 4, 16), floor: float = 0.1) -> np.ndarray:
    """How frequency bands move together: correlations between ``bands`` wide bands of a log-mel spectrogram.

    For lag 0 the upper triangle including the diagonal, for every other lag (in 10 ms frames) the full matrix of
    band i at t + lag against band j at t.  ``floor`` is added to the band variances, so silent bands give values near 0.
    """
    Z = S.reshape(bands, S.shape[0] // bands, -1).mean(axis=1).astype(np.float32)
    Z = Z - Z.mean(axis=1, keepdims=True)
    T = Z.shape[1]
    Z = Z / np.sqrt((Z**2).mean(axis=1, keepdims=True) + floor)
    out = []
    for lag in lags:
        C = Z[:, lag:] @ Z[:, : T - lag].T / T if T > lag else np.zeros((bands, bands), np.float32)
        out.append(C[np.triu_indices(bands)] if lag == 0 else C.ravel())
    return np.concatenate(out).astype(np.float32)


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


# ---------------------------------------------------------------------------------------------
# Temporal pooling: how atoms are arranged in time, not just how much each one fires.

POOL_BLOCKS = ("global", "multiscale", "modulation", "cooc")
MOD_LAGS = (2, 4, 8, 16, 32, 64)  # code frames (10 ms): 20 ms ... 640 ms


def _slice(code: dict, t0: int, t1: int | None) -> dict:
    return dict(code, Ez2=code["Ez2"][:, t0:t1], pip=code["pip"][:, t0:t1])


def _multiscale(E: np.ndarray, win: int = 50) -> np.ndarray:
    """Per atom: std and max over 0.5 s windows (hop 0.25 s) of log windowed energy rate."""
    K, T = E.shape
    if T <= win:
        r = np.log(1e-3 + E.sum(axis=1, keepdims=True) / max(T, 1))
    else:
        cs = np.concatenate([np.zeros((K, 1)), np.cumsum(E, axis=1, dtype=np.float64)], axis=1)
        st = np.arange(0, T - win + 1, win // 2)
        r = np.log(1e-3 + (cs[:, st + win] - cs[:, st]) / win)
    return np.concatenate([r.std(axis=1), r.max(axis=1)])


def _modulation(P: np.ndarray) -> np.ndarray:
    """Per atom: normalised autocorrelation of the activation sequence at MOD_LAGS (rhythm)."""
    K, T = P.shape
    out = np.zeros((K, len(MOD_LAGS)))
    if T < 2:
        return out.ravel()
    n = 1 << int(np.ceil(np.log2(2 * T)))
    F = np.fft.rfft(P, n=n, axis=1)
    ac = np.fft.irfft(F * F.conj(), n=n, axis=1)
    norm = ac[:, :1] + 1e-6
    for j, lag in enumerate(MOD_LAGS):
        if lag < T:
            out[:, j] = ac[:, lag] / norm[:, 0]
    return out.ravel()


def _cooc(P: np.ndarray, half: int = 16) -> np.ndarray:
    """Atom co-activation within +-half frames (160 ms): log symmetric rate (upper triangle incl.
    diagonal) and ordering asymmetry (a before b minus b before a, strict upper triangle)."""
    K, T = P.shape
    cs = np.concatenate([np.zeros((K, 1)), np.cumsum(P, axis=1, dtype=np.float64)], axis=1)
    t = np.arange(T)
    fwd = cs[:, np.minimum(t + half + 1, T)] - cs[:, t + 1]  # activations in (t, t+half]
    bwd = cs[:, t] - cs[:, np.maximum(t - half, 0)]           # activations in [t-half, t)
    after = P @ fwd.T / max(T, 1) * 100.0   # after[a, b]: rate of b following a
    before = P @ bwd.T / max(T, 1) * 100.0
    sym = after + before
    iu, iu1 = np.triu_indices(K), np.triu_indices(K, 1)
    return np.concatenate([np.log(1e-3 + sym[iu]), (after - before)[iu1]])


def temporal_pool(code: dict, blocks=POOL_BLOCKS, t0: int = 0, t1: int | None = None) -> list[np.ndarray]:
    """List of feature blocks for frames [t0, t1) (one array per requested block)."""
    c = _slice(code, t0, t1)
    E, P = c["Ez2"].astype(np.float32), c["pip"].astype(np.float32)
    fns = {"global": lambda: pool(c), "multiscale": lambda: _multiscale(E),
           "modulation": lambda: _modulation(P), "cooc": lambda: _cooc(P)}
    return [np.asarray(fns[b](), np.float32) for b in blocks]
