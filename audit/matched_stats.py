"""Paired clip outcomes and conditional source-resampling intervals."""

from collections import Counter

import numpy as np

from .matched import ARMS

BOOTSTRAP_SEED = 4729
BOOTSTRAPS = 5000


def source_sensitivity(sources, differences):
    """Keep every query from a source together, including all split seeds.

    The estimand weights query rows equally. Resample whole source clusters,
    then divide their summed contrasts by their summed row counts.
    """
    _, groups, size = np.unique(sources, return_inverse=True, return_counts=True)
    if not len(size):
        raise ValueError("Empty stratum")
    total = np.bincount(groups, weights=differences)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for start in range(0, BOOTSTRAPS, 100):
        k = rng.integers(len(size), size=(min(100, BOOTSTRAPS - start), len(size)))
        values.extend(total[k].sum(axis=1) / size[k].sum(axis=1))
    return {
        "source_count": len(size),
        "percentiles_2_5_97_5_pp": np.percentile(values, [2.5, 97.5]).tolist(),
        "equal_source_weight_pp": float((total / size).mean()),
    }


def metrics(pred, truth):
    """Summarize query-by-draw predictions, including the direction of changes."""
    correct = pred == truth[:, None, None]
    original, placebo, targeted = correct.transpose(2, 0, 1)
    accuracy = 100 * correct.mean(axis=(0, 1))
    return {
        "row_seed_count": len(truth),
        "row_seed_draw_count": original.size,
        "accuracy_pct": dict(zip(ARMS, accuracy.tolist(), strict=True)),
        "placebo_minus_targeted_pp": float(accuracy[1] - accuracy[2]),
        "placebo_minus_original_pp": float(accuracy[1] - accuracy[0]),
        "original_minus_targeted_pp": float(accuracy[0] - accuracy[2]),
        "placebo_only_correct": int((placebo & ~targeted).sum()),
        "targeted_only_correct": int((targeted & ~placebo).sum()),
        "placebo_label_flips_from_original": int(
            (pred[:, :, 1] != pred[:, :, 0]).sum()
        ),
        "targeted_label_flips_from_original": int(
            (pred[:, :, 2] != pred[:, :, 0]).sum()
        ),
    }


def per_seed(trial, labels):
    predictions = trial.predictions
    fold_accuracy = [
        (predictions[trial.folds == f] == labels[trial.folds == f, None, None]).mean(
            axis=(0, 1)
        )
        for f in np.unique(trial.folds)
    ]
    per_draw = (predictions == labels[:, None, None]).mean(axis=0)
    return {
        **metrics(predictions, labels),
        "fold_mean_accuracy_pct": dict(
            zip(ARMS, (100 * np.mean(fold_accuracy, axis=0)).tolist(), strict=True)
        ),
        "draw_placebo_minus_targeted_pp": (
            100 * (per_draw[:, 1] - per_draw[:, 2])
        ).tolist(),
        "status_counts": dict(Counter(trial.status)),
        "same_source_and_label": int((trial.aligned > 0).sum()),
        "max_same_source_supports": int(trial.hits.max()),
        "logistic_fits": trial.fits,
    }


def summarize(trials, labels, sources):
    """Count all rows and separately report the feasible interventions."""
    pred = np.concatenate([t.predictions for t in trials])
    truth = np.tile(labels, len(trials))
    source = np.tile(sources, len(trials))
    status = np.concatenate([t.status for t in trials])
    eligible = status == "eligible"
    aligned = np.concatenate([t.aligned for t in trials]) > 0
    correct = (pred == truth[:, None, None]).mean(axis=1)
    delta = 100 * (correct[:, 1] - correct[:, 2])
    strata = {}
    for name, mask in {
        "all": np.ones(len(truth), dtype=bool),
        "eligible": eligible,
        "eligible_with_matching_label": eligible & aligned,
        "eligible_cross_label_only": eligible & ~aligned,
    }.items():
        if not np.any(mask):
            strata[name] = None
            continue
        strata[name] = metrics(pred[mask], truth[mask])
        if name in {"all", "eligible"}:
            strata[name]["placebo_minus_targeted_resampling"] = source_sensitivity(
                source[mask], delta[mask]
            )
    skipped = (status != "unexposed") & ~eligible
    return {
        "draws_per_seed": pred.shape[1],
        "by_seed": {t.seed: per_seed(t, labels) for t in trials},
        "status_counts": dict(Counter(status)),
        "skipped_exposed_max_shift_pp": float(100 * skipped.mean()),
        "strata": strata,
    }
