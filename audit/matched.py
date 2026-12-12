"""Paired support replacements for the two audio classification probes."""

import warnings
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ARMS = ("original", "placebo", "targeted")
SEEDS = (42, *range(10))
DRAW_SEED = 20261212


@dataclass(frozen=True)
class Fold:
    number: int
    support: np.ndarray
    test: np.ndarray
    unused: np.ndarray


def stock_folds(labels, seed, shots=8):
    """Reconstruct the five fits including the carried permutation of local indices."""
    order = None
    quota = len(np.unique(labels)) * shots
    for number, (train, test) in enumerate(
        KFold(5, shuffle=True, random_state=seed).split(labels), start=1
    ):
        if order is None:
            order = np.arange(len(train))
        order = np.random.RandomState(seed).permutation(order)
        used = Counter()
        support = []
        for i in train[order]:
            if used[labels[i]] < shots:
                used[labels[i]] += 1
                support.append(i)
                if len(support) == quota:
                    break
        if len(support) != quota:
            raise ValueError(f"Unfilled label quota at seed {seed}, fold {number}")
        yield Fold(number, np.array(support), test, np.setdiff1d(train, support))


@dataclass(frozen=True)
class Pool:
    # Removals are positions within the support. Donors are global row IDs.
    targeted: np.ndarray
    placebo: np.ndarray
    donors: np.ndarray


def match_pools(fold, labels, sources, source):
    """Plan a joint intervention using only training labels and the query source."""
    same = sources[fold.support] == source
    support_y = labels[fold.support]
    unused = fold.unused[sources[fold.unused] != source]
    pools = []
    gaps = set()
    for label in np.unique(support_y[same]):
        targeted = np.flatnonzero(same & (support_y == label))
        placebo = np.flatnonzero(~same & (support_y == label))
        donors = unused[labels[unused] == label]
        if len(placebo) < len(targeted):
            gaps.add("placebo")
        if len(donors) < len(targeted):
            gaps.add("donors")
        pools.append(Pool(targeted, placebo, donors))
    if not pools:
        return "unexposed", []
    if gaps:
        return "insufficient_" + "_and_".join(sorted(gaps)), []
    return "eligible", pools


def draw_pair(fold, pools, seed, source, draw):
    """Vary the removed rows while holding replacement IDs and class counts fixed."""
    if not pools:
        raise ValueError("No feasible matched replacement")
    rng = np.random.default_rng([DRAW_SEED, seed, fold.number, int(source), draw])
    placebo = fold.support.copy()
    targeted = fold.support.copy()
    for pool in pools:
        count = len(pool.targeted)
        inserts = rng.choice(pool.donors, count, replace=False)
        targeted[pool.targeted] = inserts
        placebo[rng.choice(pool.placebo, count, replace=False)] = inserts
    return placebo, targeted


@dataclass
class Trial:
    seed: int
    folds: np.ndarray
    status: np.ndarray
    hits: np.ndarray
    aligned: np.ndarray
    predictions: np.ndarray  # row, draw, arm
    fits: dict


def evaluate(features, labels, sources, folds, seed, draws, max_iter=None):
    """Fit once per fold for stock, once per source/fold/draw for each swapped arm.

    max_iter=None runs the Euclidean nearest-neighbour diagnostic.
    """
    size = len(labels)
    if draws < 1:
        raise ValueError("Need at least one draw")
    fits = {arm: Counter(count=0, warnings=0, max_iterations=0) for arm in ARMS}
    out = Trial(
        seed,
        np.zeros(size, dtype=int),
        np.full(size, "unexposed", dtype=object),
        np.zeros(size, dtype=int),
        np.zeros(size, dtype=int),
        np.empty((size, draws, 3), dtype=labels.dtype),
        fits,
    )

    def predict(support, test, arm):
        if max_iter is None:
            d = cdist(features[test], features[support], metric="sqeuclidean")
            return labels[support[np.argmin(d, axis=1)]]
        model = LogisticRegression(max_iter=max_iter, random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(features[support], labels[support])
        info = fits[arm]
        for warning in caught:
            if not issubclass(warning.category, ConvergenceWarning):
                raise warning.message
            info["warnings"] += 1
        info["count"] += 1
        info["max_iterations"] = max(info["max_iterations"], int(model.n_iter_.max()))
        return model.predict(features[test])

    for fold in folds:
        support, test = fold.support, fold.test
        if np.any(out.folds[test]) or len(np.unique(test)) != len(test):
            raise ValueError("Repeated test index")
        out.folds[test] = fold.number
        out.predictions[test] = predict(support, test, "original")[:, None, None]
        for source in np.intersect1d(sources[test], sources[support]):
            queries = test[sources[test] == source]
            hits = support[sources[support] == source]
            out.hits[queries] = len(hits)
            out.aligned[queries] = (labels[queries, None] == labels[hits]).sum(axis=1)
            status, pools = match_pools(fold, labels, sources, source)
            out.status[queries] = status
            if status != "eligible":
                continue
            for draw in range(draws):
                placebo, targeted = draw_pair(fold, pools, seed, source, draw)
                out.predictions[queries, draw, 1] = predict(placebo, queries, "placebo")
                out.predictions[queries, draw, 2] = predict(
                    targeted, queries, "targeted"
                )
    if not np.all(out.folds):
        raise ValueError("Incomplete test partition")
    return out
