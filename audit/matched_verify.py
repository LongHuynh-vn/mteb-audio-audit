"""Verify matched control tables from the published results, without local audio."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .matched import DRAW_SEED, SEEDS, Trial, stock_folds
from .matched_run import MODELS, RESULTS, TASKS, compare_manifest, digest
from .matched_stats import BOOTSTRAP_SEED, BOOTSTRAPS, summarize


def expected_rows(labels, sources, folds):
    """Recount candidate supply by label and source independently of the sampler."""
    expected = {}
    for seed, splits in folds.items():
        for f in splits:
            support = Counter(labels[f.support])
            if set(support.values()) != {8} or set(support) != set(labels):
                raise ValueError("Invalid shot count")
            spare = Counter(labels[f.unused])
            source_support = Counter(
                zip(sources[f.support], labels[f.support], strict=True)
            )
            source_spare = Counter(
                zip(sources[f.unused], labels[f.unused], strict=True)
            )
            by_source = {}
            for source in np.unique(sources[f.test]):
                hits, gaps = 0, set()
                for label in support:
                    k = source_support[source, label]
                    hits += k
                    if support[label] - k < k:
                        gaps.add("placebo")
                    if spare[label] - source_spare[source, label] < k:
                        gaps.add("donors")
                status = "eligible" if hits else "unexposed"
                if gaps:
                    status = "insufficient_" + "_and_".join(sorted(gaps))
                by_source[source] = status, hits
            for i in f.test:
                status, hits = by_source[sources[i]]
                aligned = source_support[sources[i], labels[i]]
                expected[seed, i] = f.number, status, hits, aligned
    return expected


def read_trial(rows, method, seed, draws, labels, sources, expected, scores, fits):
    n = len(labels)
    pred = np.empty((n, draws, 3), dtype=int)
    folds, hits, aligned = np.empty((3, n), dtype=int)
    status = np.empty(n, dtype=object)
    allowed = set(labels)
    groups = set()
    for i, label in enumerate(labels):
        r = next(rows)
        reported = (
            r["method"],
            int(r["seed"]),
            int(r["row"]),
            int(r["label"]),
            int(r["fold"]),
            r["status"],
            int(r["hits"]),
            int(r["aligned"]),
        )
        if reported != (method, seed, i, label, *expected[seed, i]):
            raise ValueError(f"Incorrect metadata for {method}, seed {seed}, row {i}")
        folds[i], status[i], hits[i], aligned[i] = expected[seed, i]
        original = int(r["original"])
        if method != "1nn":
            column = "prediction" if method == "logistic100" else "prediction_500"
            if original != int(scores[seed, i][column]):
                raise ValueError(
                    f"Stock prediction differs for {method}, seed {seed}, row {i}"
                )
        pred[i, :, 0] = original
        for j, arm in enumerate(("placebo", "targeted"), 1):
            values = list(map(int, r[arm].split()))
            if (
                len(values) != draws
                or original not in allowed
                or not allowed.issuperset(values)
            ):
                raise ValueError("Incorrect prediction count or class")
            if status[i] != "eligible" and set(values) != {original}:
                raise ValueError("Changed a query outside the eligible groups")
            pred[i, :, j] = values
        if status[i] == "eligible":
            groups.add((folds[i], sources[i]))
    limit = {"1nn": 0, "logistic100": 100, "logistic500": 500}[method]
    for arm in ("original", "placebo", "targeted"):
        count = (5 if arm == "original" else len(groups) * draws) if limit else 0
        f = fits[arm]
        if (
            f["count"] != count
            or not 0 <= f["warnings"] <= count
            or not 0 <= f["max_iterations"] <= limit
        ):
            raise ValueError("Implausible fit diagnostics")
    return Trial(seed, folds, status, hits, aligned, pred, fits)


def verify(task, encoder):
    prefix = f"{task}_{encoder}"
    summary = json.loads((RESULTS / f"{prefix}.json").read_text())
    path = RESULTS / f"{prefix}.csv.gz"
    meta = json.loads(Path(f"results/encoders/{prefix}.json").read_text())
    name, label, source = TASKS[task]
    with Path(f"results/splits/{task}_rows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    labels = np.array([int(r[label]) for r in rows])
    sources = np.array([int(r[source]) for r in rows])
    row_hash = hashlib.sha256(
        "".join(r[name] + "\n" for r in rows).encode()
    ).hexdigest()
    if (
        [int(r["row"]) for r in rows] != list(range(len(rows)))
        or summary["task"] != task
        or summary["encoder"] != encoder
        or summary["prediction_sha256"] != digest(path)
        or summary["row_sha256"] != row_hash
        or row_hash != meta["row_sha256"]
        or summary["feature_sha256"] != meta["sha256"]
        or summary["draw_seed"] != DRAW_SEED
        or summary["bootstrap_seed"] != BOOTSTRAP_SEED
        or summary["bootstraps"] != BOOTSTRAPS
    ):
        raise ValueError(f"Incorrect metadata for {prefix}")

    folds = {seed: list(stock_folds(labels, seed)) for seed in SEEDS}
    compare_manifest(folds, Path(f"results/splits/{task}.csv.gz"))
    expected = expected_rows(labels, sources, folds)
    with gzip.open(f"results/scores/{prefix}.csv.gz", "rt") as stream:
        scores = {
            (int(r["seed"]), int(r["row"])): r
            for r in csv.DictReader(stream)
            if r["protocol"] == "stock" and int(r["seed"]) in SEEDS[:3]
        }
    methods = summary["methods"]
    retried = any(
        f["warnings"]
        for s in methods["logistic100"]["by_seed"].values()
        for f in s["logistic_fits"].values()
    )
    if set(methods) != {"1nn", "logistic100"} | ({"logistic500"} if retried else set()):
        raise ValueError("Missing or unexpected methods")
    verified = {}
    with gzip.open(path, "rt") as stream:
        table = csv.DictReader(stream)
        for method, result in methods.items():
            seeds, draws = (SEEDS, 10) if method == "1nn" else (SEEDS[:3], 2)
            trials = [
                read_trial(
                    table,
                    method,
                    seed,
                    draws,
                    labels,
                    sources,
                    expected,
                    scores,
                    result["by_seed"][str(seed)]["logistic_fits"],
                )
                for seed in seeds
            ]
            actual = json.loads(json.dumps(summarize(trials, labels, sources)))
            if actual != result:
                raise ValueError(f"{prefix} {method} summary differs from predictions")
            verified[method] = trials
        if next(table, None) is not None:
            raise ValueError("Extra prediction rows")
    print(f"Verified {prefix} against the stock predictions and paired summaries")
    return labels, sources, folds, verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--encoder", choices=MODELS)
    args = parser.parse_args()
    for task in [args.task] if args.task else TASKS:
        for encoder in [args.encoder] if args.encoder else MODELS:
            verify(task, encoder)
