"""Exploratory UrbanSound8K stratification by exact active sample sharing."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .matched_run import MODELS
from .matched_stats import metrics, source_sensitivity
from .matched_verify import verify

TASK = "urbansound8K"
WAVE = Path("results/wave")
OUTPUT = Path(f"results/matched_wave/{TASK}.json")


def exact_exposure(folds, sources, pairs):
    """Reduce multiple windows and multiple supports to one flag per query and seed."""
    peers = defaultdict(set)
    for i, j in pairs:
        peers[i].add(j)
        peers[j].add(i)
    flags = {}
    for seed, splits in folds.items():
        # Column one is any matching support. Column two restricts to same source.
        rows = np.zeros((len(sources), 2), dtype=bool)
        for f in splits:
            support = set(f.support)
            for i in f.test:
                if i in peers:
                    hits = peers[i] & support
                    rows[i] = bool(hits), any(sources[j] == sources[i] for j in hits)
        flags[seed] = rows
    return flags


def summarize_exact(trials, labels, sources, flags):
    rows = np.concatenate([flags[t.seed] for t in trials])
    exact, same_source = rows.T
    eligible = np.concatenate([t.status == "eligible" for t in trials])
    pred = np.concatenate([t.predictions for t in trials])
    ids = np.tile(np.arange(len(labels)), len(trials))
    correct = (pred == labels[ids, None, None]).mean(axis=1)
    delta = 100 * (correct[:, 1] - correct[:, 2])
    result = {
        "seeds": [t.seed for t in trials],
        "row_seed_count": len(ids),
        "any_exact_count": int(exact.sum()),
        "exact_other_source_only_count": int((exact & ~same_source).sum()),
        "exact_outside_eligible_count": int((exact & ~eligible).sum()),
        "all_placebo_minus_targeted_pp": float(delta.mean()),
    }
    for key, mask in {
        "eligible_exact": eligible & exact,
        "eligible_without_exact": eligible & ~exact,
    }.items():
        if not mask.any():
            result[key] = None
            continue
        result[key] = {
            **metrics(pred[mask], labels[ids[mask]]),
            "unique_clips": len(np.unique(ids[mask])),
            "weighted_contribution_pp": float(delta[mask].sum() / len(ids)),
            "placebo_minus_targeted_resampling": source_sensitivity(
                sources[ids[mask]], delta[mask]
            ),
        }
    return result


def analyze():
    summary = json.loads((WAVE / "summary.json").read_text())
    with (WAVE / f"{TASK}_runs.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    pairs = {(int(r["a_row"]), int(r["b_row"])) for r in runs}
    if (
        len(runs) != summary[TASK]["active_runs"]
        or len(pairs) != summary[TASK]["active_pairs"]
    ):
        raise ValueError("Unexpected run inventory")
    with (WAVE / f"{TASK}_stock.csv").open() as stream:
        stock = {
            int(r["b_row"]) for r in csv.DictReader(stream) if int(r["active_runs"])
        }
    with (WAVE / "protocols.csv").open() as stream:
        counts = {
            int(r["seed"]): (int(r["test_rows"]), int(r["same_source_test_rows"]))
            for r in csv.DictReader(stream)
            if r["dataset"] == TASK and r["protocol"] == "stock"
        }
    result = {
        key: summary[key] for key in ("minimum_ms", "block_frames", "minimum_changes")
    }
    for encoder in MODELS:
        labels, sources, folds, methods = verify(TASK, encoder)
        flags = exact_exposure(folds, sources, pairs)
        if set(np.flatnonzero(flags[42][:, 1])) != stock:
            raise ValueError("Seed 42 differs from the direct waveform ledger")
        if counts != {s: tuple(marked.sum(axis=0)) for s, marked in flags.items()}:
            raise ValueError("Exact counts differ from the waveform protocol table")
        result[encoder] = {
            method: summarize_exact(trials, labels, sources, flags)
            for method, trials in methods.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = analyze()
    if args.check:
        if result != json.loads(OUTPUT.read_text()):
            raise ValueError(
                f"{OUTPUT} differs from the waveform and prediction tables"
            )
        print(f"Verified {OUTPUT}")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
