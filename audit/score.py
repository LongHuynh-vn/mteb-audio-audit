"""Score frozen neural features and keep out-of-fold predictions for independent checks."""

import argparse
import json
import warnings
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from audit.fetch import REV
from audit.protocol import ENCODERS, SEEDS, csv_writer, features, load, supports

OUT = Path("results/scores")


def fit_predict(x, labels, train, test, seed, budget):
    model = LogisticRegression(random_state=seed, max_iter=budget)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x[train], labels[train])
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            raise w.message
    return model.predict(x[test]), int(np.max(model.n_iter_)), len(caught)


def paired_interval(per_clip, sources, repeats=10000, seed=681):
    """Resample all rows of a source together, conditional on observed predictions."""
    _, ids, n = np.unique(sources, return_inverse=True, return_counts=True)
    total = np.bincount(ids, weights=per_clip)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, repeats, 128):
        indices = rng.integers(len(n), size=(min(128, repeats - start), len(n)))
        draws.append(total[indices].sum(axis=1) / n[indices].sum(axis=1))
    return np.percentile(np.concatenate(draws), [2.5, 97.5]).tolist()


def contrasts(clips, runs, correct):
    result = []
    others = ["stock", "reset5", "group5"]
    if clips.task == "urbansound8K":
        others.append("reset10")
    for a in others:
        b = "supplied"
        by_seed = {}
        for seed in SEEDS:
            score = {r["protocol"]: r["accuracy"] for r in runs if r["seed"] == seed}
            by_seed[seed] = score[a] - score[b]
        mean_difference = np.mean(
            [correct[(s, a)].astype(float) - correct[(s, b)] for s in SEEDS[1:]], axis=0
        )
        differences = [by_seed[s] for s in SEEDS[1:]]
        result.append(
            {
                "contrast": f"{a} minus {b}",
                "seed_42_fold_mean_delta": by_seed[42],
                "seeds_0_to_9_fold_mean_delta": float(np.mean(differences)),
                "seeds_0_to_9_fold_mean_range": [min(differences), max(differences)],
                "seeds_0_to_9_positive": int(np.sum(np.array(differences) > 0)),
                "seeds_0_to_9_pooled_delta": float(np.mean(mean_difference)),
                "seeds_0_to_9_conditional_pooled_source_percentiles": paired_interval(
                    mean_difference, clips.source
                ),
            }
        )
    return result


def score(task, encoder):
    clips = load(task)
    x = features(clips, encoder)
    runs, correct, converged = [], {}, {}
    prefix = f"{task}_{encoder}"
    with csv_writer(
        OUT / f"{prefix}.csv.gz",
        ["seed", "protocol", "fold", "row", "prediction", "prediction_500"],
    ) as out:
        for seed, protocol in product(SEEDS, clips.protocols):
            first = np.full(len(x), -1, dtype=int)
            second = first.copy()
            folds = []
            for fold, support, test in supports(clips, seed, protocol):
                y = clips.label
                pred, steps, warns = fit_predict(x, y, support, test, seed, 100)
                if warns:
                    retry, more, residual = fit_predict(x, y, support, test, seed, 500)
                else:
                    retry, more, residual = pred, steps, 0
                first[test] = pred
                second[test] = retry
                folds.append(
                    {
                        "fold": fold,
                        "n": len(test),
                        "correct": int((pred == y[test]).sum()),
                        "correct_500": int((retry == y[test]).sum()),
                        "iterations": steps,
                        "iterations_500": more,
                        "warnings": warns,
                        "warnings_500": residual,
                        "changed": int((retry != pred).sum()),
                    }
                )
                out.writerows(
                    (seed, protocol, fold, j, first[j], second[j]) for j in test
                )
            if np.any(first == -1):
                raise ValueError("Missing out-of-fold predictions")
            correct[seed, protocol] = first == clips.label
            converged[seed, protocol] = second == clips.label
            runs.append(
                {
                    "seed": seed,
                    "protocol": protocol,
                    "accuracy": float(np.mean([f["correct"] / f["n"] for f in folds])),
                    "accuracy_500": float(
                        np.mean([f["correct_500"] / f["n"] for f in folds])
                    ),
                    "pooled": float(correct[seed, protocol].mean()),
                    "pooled_500": float(converged[seed, protocol].mean()),
                    "folds": folds,
                }
            )
            print(
                prefix,
                seed,
                protocol,
                round(runs[-1]["accuracy"], 5),
                sum(f["warnings"] for f in folds),
                flush=True,
            )

    means = {
        p: {
            m: float(
                np.mean([r[m] for r in runs if r["protocol"] == p and r["seed"] != 42])
            )
            for m in ["accuracy", "accuracy_500", "pooled", "pooled_500"]
        }
        for p in clips.protocols
    }
    summary = {
        "dataset": task,
        "encoder": encoder,
        "max_iter": 100,
        "retry_on_warning": 500,
        "fits": sum(len(r["folds"]) for r in runs),
        "warnings": sum(f["warnings"] for r in runs for f in r["folds"]),
        "warnings_500": sum(f["warnings_500"] for r in runs for f in r["folds"]),
        "means_0_to_9": means,
        "contrasts": contrasts(clips, runs, correct),
        "runs": runs,
    }
    (OUT / f"{prefix}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=REV)
    parser.add_argument("--model", choices=ENCODERS)
    args = parser.parse_args()
    for task in [args.task] if args.task else REV:
        for encoder in [args.model] if args.model else ENCODERS:
            score(task, encoder)
