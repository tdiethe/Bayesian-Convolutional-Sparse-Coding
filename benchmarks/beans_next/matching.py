"""Same-source matching: embed clips so that recordings of one source lie close together (no labels).

    python -m benchmarks.beans_next.matching --model models/bcsc_k64_l32_median_v2.npz \
        --out models/same_source_k64_l32_median_v2.npz

1. Cut 3 s crops from every recording of the unlabelled pretraining corpus and compute crop features: the pooled
   BCSC posterior, per-band log-mel statistics, and correlations between log-mel bands (see ``SOURCES``).
2. Fit the two-covariance model of ``bcsc.compare`` on crops grouped by recording.
3. A clip is the unit-norm mean embedding of its loudest 3 s crops (a shorter clip is one crop); clips are compared by
   cosine in that space.  (Evenly spaced crops score 0.018 lower on the dev set: many hold only background.)

The settings below were chosen on the species dev set (``benchmarks.beans_next.devset``), not on the benchmark; results
are flat around them.  On the dev set the learned space clearly beats cosine matching of code and log-mel
statistics from about 1 s of audio, and not for shorter clips, so ``evaluate.py --same-source`` keeps plain cosine
matching for tasks whose median clip is shorter than ``MIN_SECONDS``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from bcsc.compare import SameSource
from bcsc.features import band_correlations, encode, logmel_stats, pool
from bcsc.model import BayesianCSC
from benchmarks.beans_next.data import DEFAULT_ROOT, load_logmel

FPS = 100  # log-mel frames per second
WIN = 300  # crop length in frames (3 s)
FIT_CROPS = 4  # crops per corpus recording when fitting the model
CLIP_CROPS = 10  # at most this many crops per clip when matching
MIN_SECONDS = 1.0  # tasks with a shorter median clip keep plain cosine matching
FLOORS = (0.3, 10.0)  # energy floors inside the logs of the pooled code features (see bcsc.features.pool)
N_STATS, N_CORR = 192, 648  # log-mel statistics and band correlations; the code features come first
SOURCES = {"bcsc": ("code",), "logmel": ("stats",), "both": ("code", "stats"), "logmel+corr": ("stats", "corr"),
           "both+corr": ("code", "stats", "corr")}


def cut(S: np.ndarray, n: int, win: int = WIN) -> list[np.ndarray]:
    """Up to ``n`` evenly spaced crops of ``win`` frames (the whole clip if it is shorter)."""
    T = S.shape[1]
    if T <= win:
        return [S]
    return [S[:, t : t + win] for t in np.linspace(0, T - win, min(n, T // win)).astype(int)]


def loudest_crops(S: np.ndarray, n: int, win: int = WIN, step: int = 10) -> list[np.ndarray]:
    """Up to ``n`` crops of ``win`` frames that do not overlap, picked greedily by their energy above the background
    (the whole clip if it is shorter)."""
    if S.shape[1] <= win:
        return [S]
    t = np.arange(0, S.shape[1] - win + 1, step)
    total = np.concatenate([[0.0], np.cumsum(np.maximum(S, 0).sum(axis=0), dtype=np.float64)])
    energy, out = total[t + win] - total[t], []
    while len(out) < n and energy.max() >= 0:
        i = int(np.argmax(energy))
        out.append(S[:, t[i] : t[i] + win])
        energy[np.abs(t - t[i]) < win] = -1.0  # taken
    return out


def crop_features(specs: list[np.ndarray], model: BayesianCSC | None, n: int, win: int = WIN,
                  floors: tuple[tuple[float, float], ...] = (FLOORS,), pick=cut, **infer_kw) -> tuple[np.ndarray, ...]:
    """(features, clip index) of the crops of each spectrogram: [pooled BCSC posterior, log-mel statistics, band
    correlations].

    ``pick(S, n, win)`` chooses the crops (``cut`` or ``loudest_crops``).  With ``model=None`` only the log-mel features
    are computed.  Several ``floors`` give one feature matrix each, from a single encoding: (features, features,
    ..., clip index).
    """
    crops, clip = [], []
    for i, S in enumerate(specs):
        c = pick(S, n, win)
        crops += c
        clip += [i] * len(c)
    F = [np.stack([np.concatenate([logmel_stats(c), band_correlations(c)]) for c in crops])] * len(floors)
    if model is not None:
        codes = encode(model, crops, verbose=False, **infer_kw)
        F = [np.concatenate([np.stack([pool(c, floors=e) for c in codes]), f], axis=1) for e, f in zip(floors, F)]
    return *F, np.array(clip)


def columns(source: str, n_features: int) -> np.ndarray:
    """Feature columns of a source (a key of ``SOURCES``) in the layout of ``crop_features``."""
    c, n = np.arange(n_features), n_features - N_STATS - N_CORR
    blocks = {"code": c[:n], "stats": c[n : n + N_STATS], "corr": c[n + N_STATS :]}
    return np.concatenate([blocks[b] for b in SOURCES[source]])


def select(comparer: SameSource, source: str, F: np.ndarray) -> SameSource:
    """The part of a fitted model that compares ``source`` features (F as returned by ``crop_features``)."""
    c = columns(source, len(comparer.mean))
    if len(c) != len(columns(source, F.shape[1])):
        raise ValueError(f"the comparison model does not match these {source!r} features: was it fitted with this dictionary?")
    return comparer.select(c)


def fit_same_source(specs: list[np.ndarray], model: BayesianCSC | None, shrink: float = 0.3) -> SameSource:
    """Fit the comparison model on unlabelled recordings of at least two crop lengths."""
    F, g = crop_features([S for S in specs if S.shape[1] >= 2 * WIN], model, FIT_CROPS)
    return SameSource(shrink).fit(F, g)  # every source is a subset of these features: SameSource.select


class ClipEmbedder:
    """Clip embeddings for one feature source, with crop features cached per clip (or per window of a clip)."""

    def __init__(self, comparer: SameSource, model: BayesianCSC | None, root: Path = DEFAULT_ROOT, n: int = CLIP_CROPS):
        self.comparer, self.model, self.root, self.n = comparer, model, root, n
        self._features: dict = {}
        self._selected: dict[str, SameSource] = {}  # the comparison model of each source: selecting one takes a moment

    def _load(self, clip) -> np.ndarray:
        """The spectrogram of a path, or of a window (path, first frame, frames)."""
        p, t, n = clip if isinstance(clip, tuple) else (clip, 0, None)
        return load_logmel(p, self.root)[:, t : None if n is None else t + n]

    def embed(self, paths: list, source: str = "both") -> np.ndarray:
        """Unit-norm embeddings of clips, given as paths or as windows (path, first frame, frames)."""
        todo = [p for p in dict.fromkeys(paths) if p not in self._features]
        if todo:
            F, clip = crop_features([self._load(p) for p in todo], self.model, self.n, pick=loudest_crops)
            self._features.update((p, F[clip == i]) for i, p in enumerate(todo))
        F = np.concatenate([self._features[p] for p in paths])
        clip = np.repeat(np.arange(len(paths)), [len(self._features[p]) for p in paths])
        if source not in self._selected:
            self._selected[source] = select(self.comparer, source, F)
        return self._selected[source].clip_embeddings(F[:, columns(source, F.shape[1])], clip, len(paths))


def distinct_recordings(clips: list[str], exclude: list[str] = ()) -> list[str]:
    """Clips of at least two crop lengths, one per source recording, none sharing a recording with ``exclude``.

    Two clips of one recording filed as different sources would teach the model the opposite of what we want.
    """
    from benchmarks.beans_next.data import _row_sources, load_metadata

    want, sources = set(clips) | set(exclude), {}
    df = load_metadata()
    for _, r in df[df.audio_paths.map(lambda ps: any(p in want for p in ps))].iterrows():
        for p in r.audio_paths:
            if p in want:
                sources.setdefault(p, set()).update(_row_sources(r))
    seen = set().union(*(sources.get(p, set()) for p in exclude))
    out = []
    for p in clips:
        s = sources.get(p, set())
        if s & seen or p in set(exclude) or load_logmel(p).shape[1] < 2 * WIN:
            continue
        seen |= s
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=None, help="BCSC dictionary (omit for log-mel features only)")
    ap.add_argument("--clips", type=Path, default=Path("results/same_source_clips.txt"),
                    help="unlabelled recordings to learn from (no recording of an evaluated task or the dev set)")
    ap.add_argument("--make-clips", type=Path, default=None, metavar="CORPUS_LIST",
                    help="write --clips from this corpus list (one clip per recording, none in the dev set), then stop")
    ap.add_argument("--shrink", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.make_clips:
        from benchmarks.beans_next.devset import load

        out = distinct_recordings(args.make_clips.read_text().split(), load()["clip"].tolist())
        args.clips.write_text("\n".join(out) + "\n")
        print(f"wrote {args.clips}: {len(out)} clips")
        return
    if args.out is None:
        ap.error("--out is required")
    t0 = time.time()
    specs = [load_logmel(p) for p in args.clips.read_text().split()]
    m = fit_same_source(specs, BayesianCSC.load(args.model) if args.model else None, args.shrink)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    m.save(args.out)
    print(f"fitted on {sum(S.shape[1] >= 2 * WIN for S in specs)} recordings in {time.time() - t0:.0f} s; leading "
          f"same-source correlations {np.round(m.rho[:5], 2).tolist()}; wrote {args.out}")


if __name__ == "__main__":
    main()
