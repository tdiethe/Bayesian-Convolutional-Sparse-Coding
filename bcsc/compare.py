r"""Comparing clip features in a space learned from unlabelled crops: a same-source Bayes factor, and whitening.

**Same-source Bayes factor** (``SameSource``) asks which directions are stable within a recording, with the
two-covariance model of speaker verification (Gaussian PLDA).  A crop's feature vector is

    f = mean + s + e,      s ~ N(0, B)  (the source: shared by all crops of one recording),
                           e ~ N(0, W)  (what varies between crops of the same source).

W and B are estimated in closed form from crops grouped by recording, so *no labels* are needed.  Two feature
vectors are then compared by the log Bayes factor

    log p(x, y | same source) - log p(x, y | different sources),

which is large only when x and y agree in directions that are stable within a source and vary between
sources.  In the basis V with V' W V = I and V' B V = diag(lam) it separates over dimensions, with
rho = lam / (1 + lam) the correlation of two crops of the same source:

    -1/2 log(1 - rho^2) + [ rho x y - rho^2 (x^2 + y^2) / 2 ] / ((1 + lam) (1 - rho^2)).

Clips are compared by the cosine of averaged crop embeddings (``clip_embeddings``), which keeps a clip's representation
independent of its length.  ``embed`` scales every direction to unit variance and then by sqrt(rho), so an inner
product weights a direction by its same-source correlation rho.  The Bayes factor itself uses rho / (1 - rho^2), which
puts most of the weight on the few directions that hardly change within a recording.  That is right for recognising a
recording, but on the dev set it is worse for recognising the species in another recording.

**Whitening** (``Whitening``) only divides out the covariance of crop features, so that groups of correlated features do
not dominate the cosine, and ignores which crops share a recording: the control for what the same-source model learns
from them (README, "Matching in a learned space").
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def scatter(F: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unbiased within-group and between-group covariances of the rows of F.

    Groups with one member inform the between-group covariance only.
    """
    _, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    M = np.zeros((len(n), F.shape[1]))
    np.add.at(M, inv, F)
    M /= n[:, None]
    dof = int((n - 1).sum())
    if dof < 1 or len(n) < 2:
        raise ValueError("need at least two groups, and one group with two members")
    R = F - M[inv]
    W = R.T @ R / dof
    B = np.cov(M.T).reshape(W.shape) - W * np.mean(1.0 / n)  # Cov of group means = B + W E[1/n]
    return W, B


def shrunk(C: np.ndarray, shrink: float) -> np.ndarray:
    """C pulled towards the multiple of the identity with the same trace."""
    return (1 - shrink) * C + shrink * np.eye(len(C)) * np.trace(C) / len(C)


class _Embedding:
    """Clip embeddings from crop embeddings (subclasses define ``embed``)."""

    def embed(self, F: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def clip_embeddings(self, F: np.ndarray, clip: np.ndarray, n_clips: int | None = None) -> np.ndarray:
        """Unit-norm mean embedding of each clip; ``clip[i]`` is the clip that crop i belongs to."""
        E, clip = self.embed(F), np.asarray(clip)
        out = np.zeros((int(n_clips or clip.max() + 1), E.shape[1]))
        np.add.at(out, clip, E)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class Whitening(_Embedding):
    """Coordinates in which the (shrunk) covariance of standardised crop features is the identity."""

    def __init__(self, mean: np.ndarray, sd: np.ndarray, cov: np.ndarray, shrink: float = 0.3):
        self.mean, self.sd = mean, sd
        w, U = np.linalg.eigh(shrunk(cov, shrink))
        self.V = U / np.sqrt(w)

    @classmethod
    def fit(cls, F: np.ndarray, shrink: float = 0.3) -> "Whitening":
        F = np.asarray(F, np.float64)
        mean, sd = F.mean(axis=0), F.std(axis=0) + 1e-6
        return cls(mean, sd, np.cov(((F - mean) / sd).T), shrink)

    def embed(self, F: np.ndarray) -> np.ndarray:
        return ((np.asarray(F, np.float64) - self.mean) / self.sd) @ self.V


class SameSource(_Embedding):
    """Two-covariance model of feature vectors (see the module docstring).

    ``shrink`` pulls the within-source covariance (of standardised features) towards a multiple of the
    identity; ``dim`` keeps only the leading directions of between- to within-source variance.
    """

    def __init__(self, shrink: float = 0.3, dim: int | None = None):
        self.shrink, self.dim = float(shrink), dim
        self.mean = self.sd = self.W = self.B = None

    # ------------------------------------------------------------------ fitting
    def fit(self, F: np.ndarray, groups) -> "SameSource":
        F = np.asarray(F, np.float64)
        self.mean, self.sd = F.mean(axis=0), F.std(axis=0) + 1e-6
        self.W, self.B = scatter((F - self.mean) / self.sd, np.asarray(groups))
        return self._diagonalise()

    def _diagonalise(self) -> "SameSource":
        lam, V = eigh(self.B, shrunk(self.W, self.shrink))  # V' W V = I, V' B V = diag(lam)
        i = np.argsort(-lam)[: self.dim]
        self.lam, self.V = np.maximum(lam[i], 0.0), V[:, i]
        self.rho = self.lam / (1.0 + self.lam)
        return self

    def select(self, columns) -> "SameSource":
        """The model of a subset of the features (marginalising a Gaussian drops rows and columns)."""
        m = SameSource(self.shrink, self.dim)
        m.mean, m.sd = self.mean[columns], self.sd[columns]
        m.W, m.B = self.W[columns][:, columns], self.B[columns][:, columns]
        return m._diagonalise()

    def whitening(self) -> Whitening:
        """Whitening by the total covariance W + B, which ignores what the model learned about sources."""
        return Whitening(self.mean, self.sd, self.W + self.B, self.shrink)

    # ------------------------------------------------------------------ comparison
    def transform(self, F: np.ndarray) -> np.ndarray:
        """Coordinates in which crops of one source have (shrunk) covariance I and sources diag(lam)."""
        return ((np.asarray(F, np.float64) - self.mean) / self.sd) @ self.V

    def log_bayes_factor(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """(n, m) matrix of log p(x, y | same source) - log p(x, y | different sources)."""
        x, y = self.transform(X), self.transform(Y)
        c = 1.0 / ((1.0 + self.lam) * (1.0 - self.rho**2))
        quad = 0.5 * c * self.rho**2
        return ((x * (c * self.rho)) @ y.T - ((x**2) @ quad)[:, None] - ((y**2) @ quad)[None, :]
                - 0.5 * np.log1p(-self.rho**2).sum())

    def embed(self, F: np.ndarray) -> np.ndarray:
        """Unit-variance coordinates scaled by sqrt(rho): inner products weight directions by same-source correlation."""
        return self.transform(F) * np.sqrt(self.rho / (1.0 + self.lam))

    # ------------------------------------------------------------------ persistence
    def save(self, path) -> None:
        iu = np.triu_indices(len(self.mean))  # W and B are symmetric
        a = dict(mean=self.mean, sd=self.sd, W=self.W[iu], B=self.B[iu])
        np.savez_compressed(path, shrink=self.shrink, dim=-1 if self.dim is None else self.dim,
                            **{k: np.asarray(v, np.float32) for k, v in a.items()})

    @classmethod
    def load(cls, path) -> "SameSource":
        z = np.load(path, allow_pickle=False)
        m = cls(float(z["shrink"]), None if int(z["dim"]) < 0 else int(z["dim"]))
        m.mean, m.sd = z["mean"].astype(np.float64), z["sd"].astype(np.float64)
        iu = np.triu_indices(len(m.mean))
        m.W, m.B = np.zeros((2, len(m.mean), len(m.mean)))
        for M, k in ((m.W, "W"), (m.B, "B")):
            M[iu] = z[k]
            M.T[iu] = z[k]
        return m._diagonalise()
