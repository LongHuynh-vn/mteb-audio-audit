"""Replay stock support IDs and run the paired replacements on local features."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .encode import MODELS, MTEB_REV
from .fetch import REV, check, files
from .matched import DRAW_SEED, SEEDS, Trial, evaluate, stock_folds
from .matched_stats import BOOTSTRAP_SEED, BOOTSTRAPS, summarize

TASKS = {
    "esc50": ("filename", "target", "src_file"),
    "urbansound8K": ("slice_file_name", "classID", "fsID"),
}
RESULTS = Path("results/matched")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metadata(task):
    name, label, source = TASKS[task]
    rows = []
    for path, size, sha, _ in files(task):
        check(path, size, sha)
        with pq.ParquetFile(path) as shard:
            table = shard.read(columns=list(TASKS[task]), use_threads=False)
        rows.extend(table.to_pylist())
    names = [row[name] for row in rows]
    name_hash = hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
    labels = np.array([row[label] for row in rows], dtype=int)
    sources = np.array([row[source] for row in rows], dtype=int)
    return labels, sources, name_hash


def checked_features(path, name_hash, rows, task, encoder):
    meta = json.loads(path.with_suffix(".json").read_text())
    width, _, weights_sha = MODELS[encoder]
    required = {
        "dataset": f"mteb/{task}",
        "revision": REV[task],
        "model": f"google/{encoder}",
        "model_revision": "1",
        "checkpoint_sha256": weights_sha,
        "mteb_revision": MTEB_REV,
        "row_sha256": name_hash,
        "sha256": digest(path),
    }
    if any(meta.get(k) != v for k, v in required.items()):
        raise ValueError(f"Feature contents or row order do not match {path}")
    features = np.load(path, allow_pickle=False)
    if (
        features.shape != (rows, width)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
    ):
        raise ValueError(f"Invalid feature matrix {path}")
    return features, meta["sha256"]


def compare_manifest(folds, path):
    """Compare every support and test row, preserving sampler order within roles."""
    manifest = defaultdict(list)
    with gzip.open(path, "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            seed = int(r["seed"])
            if r["protocol"] == "stock" and seed in folds:
                manifest[seed, int(r["fold"]), r["role"]].append(int(r["row"]))
    for seed, splits in folds.items():
        for fold in splits:
            for role in ("support", "test"):
                key = seed, fold.number, role
                if manifest.pop(key, None) != getattr(fold, role).tolist():
                    raise ValueError(f"Stock manifest mismatch at {key}")
    if manifest:
        raise ValueError(f"Unexpected stock manifest key {next(iter(manifest))}")


def write_predictions(path, methods, labels):
    with (
        gzip.GzipFile(path, "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, newline="", encoding="utf-8") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "method",
                "seed",
                "fold",
                "row",
                "status",
                "hits",
                "aligned",
                "label",
                "original",
                "placebo",
                "targeted",
            ]
        )
        for method, trials in methods.items():
            for t in trials:
                for i, pred in enumerate(t.predictions):
                    writer.writerow(
                        [
                            method,
                            t.seed,
                            t.folds[i],
                            i,
                            t.status[i],
                            t.hits[i],
                            t.aligned[i],
                            labels[i],
                            pred[0, 0],
                            " ".join(map(str, pred[:, 1].tolist())),
                            " ".join(map(str, pred[:, 2].tolist())),
                        ]
                    )


def one_seed(
    features, labels, sources, folds, seed, draws, iterations, path, key, resume
):
    """Keep local seed checkpoints separate from the public tables."""
    if resume and path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if data["key"].item() == key:
                print(f"Reusing {path}", flush=True)
                return Trial(
                    seed,
                    data["folds"],
                    data["status"].astype(object),
                    data["hits"],
                    data["aligned"],
                    data["predictions"],
                    json.loads(data["fits"].item()),
                )
    start = time.process_time()
    trial = evaluate(features, labels, sources, folds, seed, draws, iterations)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            key=key,
            folds=trial.folds,
            status=trial.status.astype(str),
            hits=trial.hits,
            aligned=trial.aligned,
            predictions=trial.predictions,
            fits=json.dumps(trial.fits),
        )
    tmp.replace(path)
    print(f"{path} cpu_s={time.process_time() - start:.2f} {trial.fits}", flush=True)
    return trial


def run(task, encoder, labels, sources, name_hash, folds, workers=1, resume=False):
    prefix = f"{task}_{encoder}"
    features, feature_hash = checked_features(
        Path(f".local/features/{prefix}.npy"),
        name_hash,
        len(labels),
        task,
        encoder,
    )

    cache = Path(".local/matched")
    cache.mkdir(parents=True, exist_ok=True)
    identity = [
        feature_hash,
        name_hash,
        REV[task],
        hashlib.sha256(labels.tobytes() + sources.tobytes()).hexdigest(),
        digest(Path(__file__).with_name("matched.py")),
        *(version(pkg) for pkg in ("numpy", "scipy", "scikit-learn")),
    ]

    def batch(seeds, draws, iterations):
        futures = []
        for seed in seeds:
            path = cache / f"{prefix}_{iterations}_{seed}.npz"
            key = json.dumps([*identity, seed, draws, iterations])
            futures.append(
                pool.submit(
                    one_seed,
                    features,
                    labels,
                    sources,
                    folds[seed],
                    seed,
                    draws,
                    iterations,
                    path,
                    key,
                    resume,
                )
            )
        return [future.result() for future in futures]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        primary = batch(SEEDS[:3], 2, 100)
        methods = {"logistic100": primary}
        if any(fit["warnings"] for t in primary for fit in t.fits.values()):
            methods["logistic500"] = batch(SEEDS[:3], 2, 500)
        methods["1nn"] = batch(SEEDS, 10, None)

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{prefix}.csv.gz"
    write_predictions(path, methods, labels)
    summary = {
        "task": task,
        "encoder": encoder,
        "feature_sha256": feature_hash,
        "row_sha256": name_hash,
        "prediction_sha256": digest(path),
        "draw_seed": DRAW_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstraps": BOOTSTRAPS,
        "methods": {
            method: summarize(trials, labels, sources)
            for method, trials in methods.items()
        },
    }
    (RESULTS / f"{prefix}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--encoder", choices=MODELS)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse matching seed checkpoints"
    )
    args = parser.parse_args()
    for task in [args.task] if args.task else TASKS:
        labels, sources, name_hash = metadata(task)
        folds = {seed: list(stock_folds(labels, seed)) for seed in SEEDS}
        compare_manifest(folds, Path(f"results/splits/{task}.csv.gz"))
        for encoder in [args.encoder] if args.encoder else MODELS:
            run(
                task,
                encoder,
                labels,
                sources,
                name_hash,
                folds,
                args.workers,
                args.resume,
            )


if __name__ == "__main__":
    main()
