"""Access to the BEANS-Next benchmark (EarthSpeciesProject/BEANS-Next on Hugging Face).

BEANS-Next is ~188 GB of audio across 45 tasks, so we never mirror it: we download the
metadata parquet once, then fetch only the clips of the tasks being evaluated, convert each
clip to a *raw* log-mel spectrogram and cache that (a few hundred KB instead of a few MB per
clip).  Background removal is applied when loading, so one cache serves every front end.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from bcsc.frontend import LogMel, load_audio, remove_background

REPO_ID = "EarthSpeciesProject/BEANS-Next"
DEFAULT_ROOT = Path(os.environ.get("BEANS_NEXT_ROOT", Path.home() / "beans_next_data"))


def load_metadata(root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO_ID, "test/metadata.parquet", repo_type="dataset", local_dir=root / "hf")
    df = pd.read_parquet(path)
    df["meta"] = df["metadata"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
    df["answer"] = df["messages"].map(lambda m: next(x["content"] for x in m if x["role"] == "assistant").strip())
    df["audio_paths"] = df["audio_paths"].map(list)
    return df


def task_paths(df: pd.DataFrame, tasks: list[str]) -> list[str]:
    sub = df[df.task.isin(tasks)]
    return sorted({p for ps in sub.audio_paths for p in ps})


def _cache_file(root: Path, rel: str) -> Path:
    return root / "logmel_raw" / (Path(rel).stem + ".npy")


def fetch_and_featurize(
    paths: list[str],
    root: Path = DEFAULT_ROOT,
    frontend: LogMel | None = None,
    workers: int = 8,
    keep_audio: bool = False,
) -> None:
    """Download each clip, compute its log-mel spectrogram, cache it as float16 .npy."""
    from huggingface_hub import hf_hub_download

    frontend = frontend or LogMel()
    (root / "logmel_raw").mkdir(parents=True, exist_ok=True)
    todo = [p for p in paths if not _cache_file(root, p).exists()]

    def work(rel: str) -> None:
        wav = hf_hub_download(REPO_ID, f"test/{rel}", repo_type="dataset", local_dir=root / "hf")
        y, sr = load_audio(wav)
        S = frontend(y, sr).astype(np.float16)
        tmp = _cache_file(root, rel).with_suffix(".tmp.npy")
        np.save(tmp, S)
        tmp.rename(_cache_file(root, rel))
        if not keep_audio:
            os.remove(wav)

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(work, todo), 1):
            if i % 100 == 0 or i == len(todo):
                print(f"  featurized {i}/{len(todo)}", flush=True)


# front end applied by load_logmel; set from the command line of the training/evaluation scripts
BACKGROUND = os.environ.get("BCSC_BACKGROUND", "median")


def load_logmel(rel: str, root: Path = DEFAULT_ROOT, background: str | None = None) -> np.ndarray:
    """(n_mels, frames) float32 log-mel spectrogram of a cached clip, background removed."""
    S = np.load(_cache_file(root, rel)).astype(np.float32)
    return remove_background(S, background or BACKGROUND)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tasks", nargs="*")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--max-examples", type=int, default=None, help="random subset per task")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exclude-tasks", nargs="*", default=[],
                    help="drop examples sharing a source recording with any of these tasks")
    ap.add_argument("--save-list", type=Path, default=None, help="append the selected clip paths to this file")
    ap.add_argument("--skip-list", type=Path, default=None,
                    help="drop examples with any clip already listed in this file (to grow a corpus as a superset)")
    ap.add_argument("--from-list", type=Path, default=None,
                    help="fetch exactly the clips in this file (e.g. results/pretrain_clips_40h.txt); with "
                         "--exclude-tasks, fail if any of them shares a source recording with those tasks")
    args = ap.parse_args()
    df = load_metadata(args.root)
    excluded = source_ids(df[df.task.isin(args.exclude_tasks)])
    if args.from_list:
        paths = sorted(set(args.from_list.read_text().split()))
        check_list_excluded(df, paths, excluded)
        print(f"{args.from_list}: {len(paths)} clips")
        fetch_and_featurize(paths, args.root, workers=args.workers)
    for t in args.tasks:
        sub = df[df.task == t]
        if excluded:
            sub = sub[~sub.apply(lambda r: bool(_row_sources(r) & excluded), axis=1)]
        if args.skip_list and args.skip_list.exists():
            skip = set(args.skip_list.read_text().split())
            sub = sub[~sub.audio_paths.map(lambda ps: any(p in skip for p in ps))]
        if args.max_examples and len(sub) > args.max_examples:
            sub = sub.sample(args.max_examples, random_state=0)
        paths = task_paths(sub, [t])
        print(f"{t}: {len(sub)} examples, {len(paths)} clips")
        fetch_and_featurize(paths, args.root, workers=args.workers)
        if args.save_list:
            with open(args.save_list, "a") as f:
                f.writelines(p + "\n" for p in paths)


def check_list_excluded(df: pd.DataFrame, paths: list[str], excluded: set) -> None:
    """Raise if a listed clip is unknown, or belongs to an example sharing a source recording with `excluded`."""
    want = set(paths)
    rows = df[df.audio_paths.map(lambda ps: any(p in want for p in ps))]
    found = {p for ps in rows.audio_paths for p in ps} & want
    if found != want:
        raise SystemExit(f"{len(want - found)} listed clips not in the BEANS-Next metadata")
    bad = rows[rows.apply(lambda r: bool(_row_sources(r) & excluded), axis=1)] if excluded else rows.iloc[:0]
    if len(bad):
        raise SystemExit(f"{len(bad)} examples in the list share a source recording with an excluded task")
    if excluded:
        print(f"  checked {len(rows)} examples: no source recording shared with the excluded tasks")


def _row_sources(r) -> set:
    """Source recordings of an example, by recording id and by original file name.

    Both are needed: some iNaturalist clips have no id in one task and one in another, but the same file name.
    """
    return {f"{ds}:{key}" for ds, sid, f in zip(r.source_datasets, r.source_audio_ids, r.source_file_paths)
            for key in (sid, Path(f).stem if f else None) if key is not None}


def clip_sources(df: pd.DataFrame) -> dict[str, set]:
    """Source recordings of every clip (as in ``_row_sources``, which pools the clips of an example)."""
    out: dict[str, set] = {}
    for r in df.itertuples():
        for p, ds, sid, f in zip(r.audio_paths, r.source_datasets, r.source_audio_ids, r.source_file_paths):
            out.setdefault(p, set()).update(f"{ds}:{k}" for k in (sid, Path(f).stem if f else None) if k is not None)
    return out


def source_ids(df: pd.DataFrame) -> set:
    """Source-recording identifiers ("dataset:id" and "dataset:file name") used by the given examples."""
    return set().union(*df.apply(_row_sources, axis=1)) if len(df) else set()


if __name__ == "__main__":
    main()
