"""Recompute the supplementary tables without decoding any audio."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from audit.matched import Trial, stock_folds
from audit.matched_stats import summarize
from audit.protocol import ENCODERS, SEEDS
from audit.verify import read, read_rows, require


def matched_table(path, method_reports, labels, groups):
    splits = {s: list(stock_folds(labels, s)) for s in SEEDS}
    with gzip.open(path, "rt") as file:
        rows = csv.DictReader(file)
        for method, report in method_reports.items():
            draws = report["draws_per_seed"]
            trials = []
            # The CSV starts at seed 42. JSON keys may be sorted lexically.
            seeds = SEEDS[:3] if method == "logistic2500" else SEEDS
            require(
                set(report["by_seed"]) == set(map(str, seeds)), "Unexpected seed set"
            )
            for s in seeds:
                key = str(s)
                metrics = report["by_seed"][key]
                fold, hits, aligned = np.zeros((3, len(labels)), dtype=int)
                for f in splits[s]:
                    fold[f.test] = f.number
                    counts = Counter(groups[f.support])
                    by_label = Counter(
                        zip(groups[f.support], labels[f.support], strict=True)
                    )
                    for j in f.test:
                        hits[j] = counts[groups[j]]
                        aligned[j] = by_label[groups[j], labels[j]]
                pred = np.zeros((len(labels), draws, 3), dtype=int)
                status = np.where(hits > 0, "eligible", "unexposed")
                for i, r in enumerate(next(rows) for _ in labels):
                    require(
                        (
                            r["method"],
                            r["seed"],
                            int(r["row"]),
                            int(r["fold"]),
                            int(r["label"]),
                            int(r["hits"]),
                            int(r["aligned"]),
                            r["status"],
                        )
                        == (
                            method,
                            key,
                            i,
                            fold[i],
                            labels[i],
                            hits[i],
                            aligned[i],
                            status[i],
                        ),
                        "Unexpected matched metadata",
                    )
                    pred[i, :, 0] = int(r["original"])
                    for arm, col in enumerate(("placebo", "targeted"), 1):
                        values = list(map(int, r[col].split()))
                        require(len(values) == draws, "Draw count changed")
                        pred[i, :, arm] = values
                    if not hits[i]:
                        require(
                            np.all(pred[i] == pred[i, 0, 0]), "Unexposed query changed"
                        )
                trials.append(
                    Trial(
                        s,
                        fold,
                        status.astype(object),
                        hits,
                        aligned,
                        pred,
                        metrics["logistic_fits"],
                    )
                )
            check = json.loads(json.dumps(summarize(trials, labels, groups)))
            require(check == report, f"{path} matched metrics changed")
        require(next(rows, None) is None, "Extra rows")


def verify_music():
    with Path("results/scope/gtzan_rows.csv").open() as stream:
        clips = list(csv.DictReader(stream))
    labels = np.array([int(r["label"]) for r in clips])
    audio = read("scope/gtzan_audio.json")
    with Path("results/scope/gtzan_pcm.csv").open() as stream:
        pcm = list(csv.DictReader(stream))
    keys = {}
    for i, (clip, p) in enumerate(zip(clips, pcm, strict=True)):
        require(i == int(p["row"]) == int(clip["row"]), "Wrong GTZAN row")
        key = (p["rate"], p["channels"], p["frames"], p["sha256_s16le"])
        require(
            keys.setdefault(key, clip["pcm_group"]) == clip["pcm_group"],
            "PCM key mismatch",
        )
    require(
        len(keys) == len({r["pcm_group"] for r in clips}), "Merged unrelated PCM keys"
    )
    for enc in ENCODERS:
        report = read(f"music/{enc}.json")
        for group in ("pcm_group", "sturm_fingerprint_group"):
            sources = np.array([int(r[group]) for r in clips])
            entry = report[group]
            require(entry["groups"] == len(set(sources)), "Wrong GTZAN grouping")
            if entry["groups"] == len(labels):
                continue
            methods = entry["methods"]
            matched_table(
                f"results/music/{enc}_{group}.csv.gz", methods, labels, sources
            )
            stock = methods["logistic100"]["by_seed"]
            require(
                abs(
                    stock["42"]["accuracy_pct"]["original"] / 100
                    - entry["mteb_seed42"]["main_score"]
                )
                < 1e-12,
                "GTZAN score mismatch",
            )
            if group == "pcm_group":
                for s in SEEDS:
                    require(
                        stock[str(s)]["status_counts"].get("eligible", 0)
                        == audio["selected"][str(s)]["full_test_rows"],
                        "Wrong duplicate exposures",
                    )


def verify_purge(task, linked=False):
    labels, sources, folds, _ = read_rows(task)
    stem = task
    if linked:
        stem += "_components"
        with Path(f"results/wave/{task}_runs.csv").open() as stream:
            edges = {
                (sources[int(r["a_row"])], sources[int(r["b_row"])])
                for r in csv.DictReader(stream)
            }
        mapping = {s: s for s in sources}
        while any(mapping[i] != mapping[j] for i, j in edges):
            for i, j in edges:
                mapping[i] = mapping[j] = min(mapping[i], mapping[j])
        with Path(f"results/purge/{stem}.csv").open() as stream:
            for i, (src, row) in enumerate(
                zip(sources, csv.DictReader(stream), strict=True)
            ):
                require(
                    [i, src, mapping[src]] == list(map(int, row.values())),
                    "Component mismatch",
                )
        sources = [mapping[s] for s in sources]
    ref = read(f"purge/{stem}.json")
    removed = Counter()
    for r in ref["folds"]:
        removed[r["seed"], r["fold"]] = r["removed"]
    original = {}
    with gzip.open(f"results/splits/{task}.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["protocol"] == "supplied" and r["role"] == "support":
                original.setdefault((int(r["seed"]), int(r["fold"])), []).append(
                    int(r["row"])
                )
    purged = {}
    with gzip.open(f"results/purge/{stem}_supports.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            purged.setdefault((int(r["seed"]), int(r["fold"])), []).append(
                int(r["row"])
            )
    require(original.keys() == purged.keys() == removed.keys(), "Incomplete purge")
    for key, support in original.items():
        held = {s for s, g in zip(sources, folds, strict=True) if g == key[1]}
        expected = [i for i in support if sources[i] not in held]
        new = purged[key]
        require(
            len(new) == len(set(new)) == len(support)
            and len(expected) + removed[key] == len(new),
            "Bad support sizes",
        )
        require(
            [i for i in new if i in support] == expected
            and not held.intersection(sources[i] for i in new),
            "Purge changed support ranking or retained a held source",
        )
        require(
            Counter(labels[i] for i in new) == Counter(labels[i] for i in support),
            "Label mix changed",
        )


if __name__ == "__main__":
    for task in ("esc50", "urbansound8K"):
        verify_purge(task)
    verify_purge("urbansound8K", linked=True)
    y, src, _, _ = read_rows("esc50")
    matched_table(
        "results/convergence/esc50_yamnet_matched.csv.gz",
        {"logistic2500": read("convergence/esc50_yamnet_matched.json")},
        np.array(y),
        np.array(src),
    )
    verify_music()
    print("Source purges, high-cap matched fits and GTZAN predictions verified")
