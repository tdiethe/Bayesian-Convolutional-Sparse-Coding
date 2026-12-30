"""A second CSC layer on the first layer's posterior code: learned pooling of atom activity.

Layer 1 turns a log-mel spectrogram into a sparse code: which atom fires when, and how strongly.
Global pooling (`bcsc.features.pool`) keeps only per-atom rates and hand-built temporal statistics
did not help. Here a second Bayesian CSC learns the recurring *arrangements* of layer-1 atoms
(sequences, combinations) from unlabeled audio, and its posterior is pooled instead.

Layer-2 input: per layer-1 atom, the posterior energy E[z^2] averaged over bins of ``hop`` code frames,
log-compressed and with the per-channel median removed, the same background removal as the log-mel front end.
The result is a (K1, T / hop) map that is ~0 where atom k is silent and positive where it fires.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .frontend import remove_background
from .model import BayesianCSC

EPS = 1e-3


def layer2_input(code: dict, hop: int) -> np.ndarray:
    """(K1, ceil(T / hop)) float32 layer-2 input from a layer-1 code dict (``Ez2`` of shape (K1, T))."""
    E = np.asarray(code["Ez2"], np.float32)
    K, T = E.shape
    nb = max(1, -(-T // hop))
    Ep = np.zeros((K, nb * hop), np.float32)
    Ep[:, :T] = E
    B = Ep.reshape(K, nb, hop).mean(axis=2)
    return remove_background(np.log(EPS + B), "median")


def save_layer2(model: BayesianCSC, hop: int, path) -> None:
    model.save(path)
    z = dict(np.load(path, allow_pickle=False))
    z["layer2_hop"] = np.array(hop)
    np.savez(path, **z)


def load_layer2(path) -> tuple[BayesianCSC, int]:
    model = BayesianCSC.load(path)
    hop = int(np.load(path, allow_pickle=False)["layer2_hop"])
    return model, hop


def code_cache(cache_dir: Path | None, rel: str) -> Path | None:
    return None if cache_dir is None else Path(cache_dir) / (Path(rel).stem + ".npz")
