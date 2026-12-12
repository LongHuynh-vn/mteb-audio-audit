"""Keep supplied test folds and skip training candidates from their sources."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from audit.fetch import REV
from audit.protocol import ENCODERS, SEEDS, csv_writer, features, load, supports
from audit.score import fit_predict

OUT = Path("results/purge")


def purge(clips, fold, seed):
    pool = np.flatnonzero(clips.fold != fold)
    held = set(clips.source[clips.fold == fold])
    counts = Counter()
    kept = []
    # Keep the original ranking of every unaffected candidate.
    for i in np.random.RandomState(seed).permutation(pool):
        label = clips.label[i]
        if clips.source[i] in held or counts[label] >= 8:
            continue
        kept.append(i)
        counts[label] += 1
    if counts != Counter(dict.fromkeys(set(clips.label), 8)):
        raise ValueError("Source purge leaves an unfilled class")
    return np.array(kept)


def link_sources(ids, edges):
    """Unite source IDs connected by any observed active match."""
    roots = {int(s): int(s) for s in ids}
    for i, j in edges:
        left, right = roots[ids[i]], roots[ids[j]]
        if left != right:
            for key, value in roots.items():
                if value == max(left, right):
                    roots[key] = min(left, right)
    return np.array([roots[s] for s in ids])


def run(task, linked=False):
    clips = load(task)
    OUT.mkdir(exist_ok=True, parents=True)
    stem = task
    if linked:
        stem += "_components"
        with Path(f"results/wave/{task}_runs.csv").open() as stream:
            ids = link_sources(
                clips.source,
                ((int(r["a_row"]), int(r["b_row"])) for r in csv.DictReader(stream)),
            )
        with (OUT / f"{stem}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["row", "source", "component"])
            writer.writerows((i, src, ids[i]) for i, src in enumerate(clips.source))
        clips = replace(clips, source=ids)
    records = []
    x = {e: features(clips, e) for e in ENCODERS}
    scores = {
        e: {
            r["seed"]: r
            for r in json.loads(Path(f"results/scores/{task}_{e}.json").read_text())[
                "runs"
            ]
            if r["protocol"] == "supplied"
        }
        for e in ENCODERS
    }
    with (
        csv_writer(OUT / f"{stem}_supports.csv.gz", ["seed", "fold", "row"]) as ids,
        csv_writer(
            OUT / f"{stem}_changed_folds.csv.gz",
            ["seed", "fold", "encoder", "row", "prediction"],
        ) as predictions,
    ):
        for seed in SEEDS:
            for fold, original, test in supports(clips, seed, "supplied"):
                filtered = purge(clips, fold, seed)
                ids.writerows((seed, fold, i) for i in filtered)
                held = set(clips.source[test])
                removed = [i for i in original if clips.source[i] in held]
                if (
                    set(original) - set(filtered) != set(removed)
                    or held.intersection(clips.source[filtered])
                    or (not removed and not np.array_equal(filtered, original))
                ):
                    raise ValueError("Source purge invariant violated")
                data = {
                    "seed": seed,
                    "fold": fold,
                    "n": len(test),
                    "removed": len(removed),
                }
                for e in ENCODERS:
                    ref = scores[e][seed]["folds"][fold - 1]
                    if removed:
                        pred, _, warns = fit_predict(
                            x[e], clips.label, filtered, test, seed, 100
                        )
                        predictions.writerows(
                            (seed, fold, e, j, y)
                            for j, y in zip(test, pred, strict=True)
                        )
                        correct = int((pred == clips.label[test]).sum())
                    else:
                        correct, warns = ref["correct"], ref["warnings"]
                    data[e] = {
                        "correct": correct,
                        "supplied_correct": ref["correct"],
                        "warnings": warns,
                    }
                records.append(data)
    summary = {
        "n_folds": len(records),
        "folds_with_replacements": sum(r["removed"] > 0 for r in records),
        "sources_shared_after_purge": 0,
        "means_0_to_9": {
            e: float(
                np.mean([r[e]["correct"] / r["n"] for r in records if r["seed"] != 42])
            )
            for e in ENCODERS
        },
        "seed42": {
            e: float(
                np.mean([r[e]["correct"] / r["n"] for r in records if r["seed"] == 42])
            )
            for e in ENCODERS
        },
        "folds": records,
    }
    (OUT / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(stem, summary["folds_with_replacements"], summary["means_0_to_9"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=REV)
    parser.add_argument(
        "--linked",
        action="store_true",
        help="Also block other IDs linked by exact signal runs",
    )
    args = parser.parse_args()
    for task in [args.task] if args.task else REV:
        run(task, args.linked)
