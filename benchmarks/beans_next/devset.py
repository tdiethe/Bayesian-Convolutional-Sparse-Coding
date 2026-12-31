"""Species-matching dev set: compare representations without touching the evaluated tasks.

    python -m benchmarks.beans_next.devset --fetch
    python -m benchmarks.beans_next.devset --model models/bcsc_k64_l32_median_v2.npz \
        --same-source models/same_source_k64_l32_median_v2.npz --out results/devset/k64_l32_median_v2.json

Why: the 4-way tasks have 40-200 examples (standard error about 0.035 each), so they cannot resolve the effects we
are after, and choosing between methods on them fits the test set.  The dev set is 785 recordings of 288 species (2-3 recordings each)
from BEANS-Next tasks we do not evaluate, sharing no source recording with an evaluated task.  The list is in
``results/devset_species.csv``.

Metric: *expected 4-way accuracy*.  Every recording is a query.  With s the similarity, one same-species recording
p against 3 confusers drawn at random from the pool wins with probability C(n, 3) / C(N, 3), where n of the N
confusers have s(q, c) < s(q, p).  Averaging this closed form over positives replaces sampled trials, so the only
sampling noise left is the choice of species.  Confuser pools: other species of the same taxonomic ``class``
(default) or of the same ``genus`` (harder).  Intervals are percentile bootstraps over species, and differences
between methods are paired.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import comb

DEVSET = Path("results/devset_species.csv")


# ---------------------------------------------------------------------------------------------- scoring
def expected_nway(S: np.ndarray, species: np.ndarray, pool: np.ndarray, n_way: int = 4) -> np.ndarray:
    """Expected n-way matching accuracy of every row of the similarity matrix S as the query.

    ``pool[i]`` is the confuser group of recording i (its taxonomic class or genus).  Queries without a
    same-species recording or with fewer than n_way - 1 confusers get NaN.  Ties count half.
    """
    out, m = np.full(len(S), np.nan), n_way - 1
    for q in range(len(S)):
        same = species == species[q]
        neg = S[q][(pool == pool[q]) & ~same]
        same[q] = False
        if not same.any() or len(neg) < m:
            continue
        pos = S[q][same][:, None]
        less = (neg < pos).sum(axis=1) + 0.5 * (neg == pos).sum(axis=1)
        out[q] = np.mean(comb(less, m) / comb(len(neg), m))
    return out


def bootstrap(a: np.ndarray, species: np.ndarray, b: np.ndarray | None = None, n: int = 2000, seed: int = 0):
    """(mean, 2.5%, 97.5%) of a, or of the paired difference a - b, resampling species."""
    d = a if b is None else a - b
    ok = ~np.isnan(d)
    _, inv = np.unique(species[ok], return_inverse=True)
    tot, cnt = np.bincount(inv, d[ok]), np.bincount(inv)
    i = np.random.default_rng(seed).integers(len(tot), size=(n, len(tot)))
    m = tot[i].sum(axis=1) / cnt[i].sum(axis=1)
    return float(d[ok].mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


# ---------------------------------------------------------------------------------------------- data
def load(path: Path = DEVSET) -> dict[str, np.ndarray]:
    """Columns ``clip``, ``species``, ``class``, ``genus`` and ``recording`` of the dev set."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    d = {k: np.array([r[k] for r in rows]) for k in ("clip", "species", "class", "recording")}
    d["genus"] = np.array([s.split()[0] for s in d["species"]])
    return d


def check(d: dict) -> None:
    """Raise if a dev recording is used by an evaluated task."""
    from benchmarks.beans_next.data import _row_sources, load_metadata, source_ids
    from benchmarks.beans_next.evaluate import DETECT_TASKS, MATCH_TASKS, PRESENCE_TASKS

    df = load_metadata()
    want = set(d["clip"])
    evaluated = source_ids(df[df.task.isin(MATCH_TASKS + DETECT_TASKS + PRESENCE_TASKS)])
    rows = df[df.audio_paths.map(lambda ps: any(p in want for p in ps))]
    bad = rows[rows.apply(lambda r: bool(_row_sources(r) & evaluated), axis=1)]
    assert not len(bad), f"{len(bad)} dev examples share a recording with an evaluated task"


# ---------------------------------------------------------------------------------------------- command line
def similarities(d: dict, model, comparer, n_crops: int) -> dict[str, np.ndarray]:
    """Similarity matrices of plain cosine, whitened and same-source matching for each feature source."""
    from bcsc.features import Standardizer
    from benchmarks.beans_next.data import load_logmel
    from benchmarks.beans_next.matching import FLOORS, SOURCES, columns, crop_features, select

    # plain cosine keeps the default pooling of evaluate.py (floors 1e-3); the learned spaces use FLOORS
    F0, F, clip = crop_features([load_logmel(p) for p in d["clip"]], model, n_crops, floors=((1e-3, 1e-3), FLOORS))
    n = len(d["clip"])
    mean = np.zeros((n, F.shape[1]))
    np.add.at(mean, clip, F0)
    mean /= np.bincount(clip)[:, None]
    out = {}
    for src in SOURCES if model is not None else ("logmel", "logmel+corr"):
        c = columns(src, F.shape[1])
        X = Standardizer().fit(mean[:, c])(mean[:, c])  # evaluate.py's cosine matching, on crop-averaged features
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        out[f"{src}, cosine"] = X @ X.T
        if comparer is not None:
            m = select(comparer, src, F)
            for name, space in (("whitened", m.whitening()), ("same-source", m)):
                E = space.clip_embeddings(F[:, c], clip, n)
                out[f"{src}, {name}"] = E @ E.T
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download and featurise the dev recordings, then stop")
    ap.add_argument("--model", type=Path, default=None, help="BCSC dictionary (omit for log-mel only)")
    ap.add_argument("--same-source", type=Path, default=None, help="comparison model from benchmarks.beans_next.matching")
    ap.add_argument("--crops", type=int, default=10, help="at most this many 3 s crops per recording")
    ap.add_argument("--against", type=Path, default=None, help="earlier --out file: also print paired differences to it")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    d = load()
    if args.fetch:
        from benchmarks.beans_next.data import fetch_and_featurize

        check(d)
        fetch_and_featurize(sorted(d["clip"]))
        return
    from bcsc.compare import SameSource
    from bcsc.model import BayesianCSC

    model = BayesianCSC.load(args.model) if args.model else None
    comparer = SameSource.load(args.same_source) if args.same_source else None
    other = json.loads(args.against.read_text())["per_query"] if args.against else {}
    res: dict = dict(model=str(args.model), same_source=str(args.same_source), crops=args.crops, table={}, per_query={})
    acc = {}
    for name, S in similarities(d, model, comparer, args.crops).items():
        for pool in ("class", "genus"):
            acc[name, pool] = a = expected_nway(S, d["species"], d[pool])
            res["table"][f"{name} / {pool}"] = bootstrap(a, d["species"])
            res["per_query"][f"{name} / {pool}"] = [None if np.isnan(v) else round(float(v), 5) for v in a]
    base = "both, cosine" if model is not None else "logmel, cosine"
    print(f"expected 4-way accuracy on {len(d['clip'])} recordings, 95% bootstrap interval over species; "
          f"difference to '{base}'")
    for (name, pool), a in acc.items():
        m, lo, hi = bootstrap(a, d["species"])
        dm, dlo, dhi = bootstrap(a, d["species"], acc[base, pool])
        line = f"  same-{pool} confusers  {name:25s} {m:.3f} [{lo:.3f}, {hi:.3f}]   {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        if f"{name} / {pool}" in other:
            b = np.array([np.nan if v is None else v for v in other[f"{name} / {pool}"]], float)
            line += "   vs --against {:+.3f} [{:+.3f}, {:+.3f}]".format(*bootstrap(a, d["species"], b))
        print(line, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
