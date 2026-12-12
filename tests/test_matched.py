import csv
import gzip
import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from audit.matched import Fold, draw_pair, evaluate, match_pools, stock_folds
from audit.matched_run import (
    MODELS,
    MTEB_REV,
    REV,
    checked_features,
    compare_manifest,
    digest,
    one_seed,
    write_predictions,
)
from audit.matched_stats import source_sensitivity, summarize
from audit.matched_verify import expected_rows, read_trial
from audit.matched_wave import exact_exposure, summarize_exact


def example():
    x = np.array([0, 0.1, 2, 0.7, 3, 0.5, 0, 0.4, 3, 0.6, 2, 0.8])[:, None]
    y = np.arange(12) % 2
    src = np.array([99, 99, 2, 3, 4, 5, 99, 7, 8, 9, 10, 11])
    folds = [
        Fold(1, np.arange(6, 10), np.arange(6), np.array([10, 11])),
        Fold(2, np.arange(4), np.arange(6, 12), np.array([4, 5])),
    ]
    return x, y, src, folds


def test_carried_permutation_under_unequal_pool_sizes():
    labels = np.arange(17) % 2
    folds = list(stock_folds(labels, 42, shots=2))
    expected = [
        [14, 12, 11, 3],
        [3, 7, 4, 2],
        [10, 14, 13, 1],
        [5, 8, 11, 2],
        [7, 1, 0, 4],
    ]
    assert [f.support.tolist() for f in folds] == expected
    for f in folds:
        assert sorted([*f.support, *f.test, *f.unused]) == list(range(17))
    with pytest.raises(ValueError, match="quota"):
        list(stock_folds(labels, 42))


def test_multilabel_source_and_exact_paired_inserts():
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1])
    src = np.arange(16)
    src[[0, 1, 2, 8, 15]] = 99
    f = Fold(1, np.arange(8), np.array([15]), np.arange(8, 15))
    status, pools = match_pools(f, labels, src, 99)
    assert status == "eligible"
    for draw in range(10):
        placebo, targeted = draw_pair(f, pools, 42, 99, draw)
        p2, t2 = draw_pair(f, pools, 42, 99, draw)
        assert np.array_equal(placebo, p2) and np.array_equal(targeted, t2)
        for arm in [placebo, targeted]:
            assert len(np.unique(arm)) == 8
            assert 8 not in arm and 15 not in arm
            np.testing.assert_array_equal(labels[arm], labels[f.support])
        assert set(placebo) - set(f.support) == set(targeted) - set(f.support)
        assert 99 not in src[targeted]
        assert (src[placebo] == 99).sum() == 3
    assert f.support.tolist() == list(range(8))


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ([10, 11], "insufficient_donors"),
        ([8], "insufficient_placebo"),
        ([8, 10], "insufficient_donors_and_placebo"),
    ],
)
def test_infeasible_pairs_roll_back_both_arms(extra, reason):
    x, y, src, folds = example()
    y[11] = 0  # Both spare clips are donors before changing their sources.
    src[extra] = 99
    status, pools = match_pools(folds[0], y, src, 99)
    assert status == reason
    with pytest.raises(ValueError, match="feasible"):
        draw_pair(folds[0], pools, 42, 99, 0)
    t = evaluate(x, y, src, folds, 42, 2)
    assert t.status[:2].tolist() == [reason, reason]
    assert np.all(t.predictions[:2] == t.predictions[:2, :1, :1])
    stats = summarize([t], y, src)
    assert stats["skipped_exposed_max_shift_pp"] == pytest.approx(100 * 2 / 12)


def test_one_fit_per_group_and_direct_refit_parity():
    x, y, src, folds = example()
    t = evaluate(x, y, src, folds, 42, 2, max_iter=100)
    assert t.hits[[0, 1, 6]].tolist() == [1, 1, 2]
    assert t.aligned[[0, 1, 6]].tolist() == [1, 0, 1]
    assert t.fits["original"]["count"] == 2
    assert t.fits["placebo"]["count"] == t.fits["targeted"]["count"] == 4
    for f in folds:
        q = f.test[src[f.test] == 99]
        _, pools = match_pools(f, y, src, 99)
        for draw in range(2):
            arms = [f.support, *draw_pair(f, pools, 42, 99, draw)]
            for arm, support in enumerate(arms):
                direct = LogisticRegression(random_state=42).fit(x[support], y[support])
                np.testing.assert_array_equal(
                    t.predictions[q, draw, arm], direct.predict(x[q])
                )
    limited = evaluate(x, y, src, folds, 42, 1, max_iter=1)
    assert limited.fits["original"]["warnings"] == 2


def test_heldout_labels_do_not_choose_donors_or_change_predictions():
    x, y, src, folds = example()
    reference = evaluate(x, y, src, folds, 42, 2)
    assert reference.predictions[0, 0].tolist() == [0, 0, 1]
    altered = y.copy()
    altered[:6] = 1 - altered[:6]
    other = evaluate(x, altered, src, folds, 42, 2)
    np.testing.assert_array_equal(reference.predictions[:6], other.predictions[:6])
    tied = evaluate(np.zeros_like(x), y, src, folds, 42, 2)
    assert not tied.predictions.any()


def test_no_exposure_is_identity_and_partial_or_repeated_tests_fail():
    x, y, src, folds = example()
    src = np.arange(len(src))
    t = evaluate(x, y, src, folds, 42, 3)
    assert np.all(t.status == "unexposed")
    assert np.all(t.predictions == t.predictions[:, :1, :1])
    stats = summarize([t], y, src)
    assert stats["strata"]["eligible"] is None
    assert stats["strata"]["all"]["placebo_minus_targeted_pp"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate(x, y, src, folds[:1], 42, 1)
    with pytest.raises(ValueError, match="Repeated"):
        evaluate(x, y, src, folds * 2, 42, 1)


def test_resampling_clusters_every_seed_and_query():
    source = np.tile([7, 7, 7, 9], 3)
    diffs = np.tile([0, 0, 90, -10], 3)
    res = source_sensitivity(source, diffs)
    assert res["source_count"] == 2
    assert res["percentiles_2_5_97_5_pp"] == [-10, 30]
    assert res["equal_source_weight_pp"] == 10
    assert diffs.mean() == 20


def test_manifest_requires_exact_order(tmp_path):
    f = Fold(1, np.array([2, 1]), np.array([0]), np.array([3]))
    path = tmp_path / "manifest.csv.gz"
    with gzip.open(path, "wt") as stream:
        stream.write("seed,protocol,fold,role,row\n42,stock,1,support,2\n")
        stream.write("42,stock,1,support,1\n42,stock,1,test,0\n")
    compare_manifest({42: [f]}, path)
    f.support.sort()
    with pytest.raises(ValueError, match="mismatch"):
        compare_manifest({42: [f]}, path)


def test_features_require_row_hash_content_hash_and_finite_values(tmp_path):
    path = tmp_path / "embeddings.npy"
    width, _, sha = MODELS["vggish"]
    x = np.zeros((2, width), dtype=np.float32)
    np.save(path, x)
    fields = {
        "dataset": "mteb/esc50",
        "revision": REV["esc50"],
        "model": "google/vggish",
        "model_revision": "1",
        "checkpoint_sha256": sha,
        "mteb_revision": MTEB_REV,
        "row_sha256": "order",
        "sha256": digest(path),
    }
    path.with_suffix(".json").write_text(json.dumps(fields))
    args = (2, "esc50", "vggish")
    assert np.array_equal(checked_features(path, "order", *args)[0], x)
    with pytest.raises(ValueError, match="order"):
        checked_features(path, "other", *args)
    x[0, 0] = np.nan
    np.save(path, x)
    with pytest.raises(ValueError, match="contents"):
        checked_features(path, "order", *args)
    fields["sha256"] = digest(path)
    path.with_suffix(".json").write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="Invalid"):
        checked_features(path, "order", *args)


def test_predictions_roundtrip_and_paired_counts(tmp_path):
    x, y, src, folds = example()
    trials = [evaluate(x, y, src, folds, seed, 3) for seed in [42, 0]]
    stats = summarize(trials, y, src)
    assert stats["strata"]["eligible_cross_label_only"]["row_seed_count"] == 2
    assert stats["strata"]["eligible_with_matching_label"]["row_seed_count"] == 4
    output = tmp_path / "predictions.csv.gz"
    write_predictions(output, {"1nn": trials}, y)
    with gzip.open(output, "rt") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    contrast = []
    for r in rows:
        for p, t in zip(r["placebo"].split(), r["targeted"].split(), strict=True):
            contrast.append(int(p == r["label"]) - int(t == r["label"]))
    total = stats["strata"]["all"]
    assert len(contrast) == total["row_seed_draw_count"] == 72
    assert total["placebo_minus_targeted_pp"] == pytest.approx(100 * np.mean(contrast))
    assert total["placebo_only_correct"] == contrast.count(1)
    assert total["targeted_only_correct"] == contrast.count(-1)


def test_seed_checkpoints_require_matching_configuration(tmp_path):
    x, y, src, folds = example()
    path = tmp_path / "seed.npz"
    first = one_seed(x, y, src, folds, 42, 2, 100, path, "baseline", False)
    resumed = one_seed(x, y, src, [], 42, 2, 100, path, "baseline", True)
    assert first.fits == resumed.fits
    np.testing.assert_array_equal(first.predictions, resumed.predictions)
    np.testing.assert_array_equal(first.status, resumed.status)
    with pytest.raises(ValueError, match="Incomplete"):
        one_seed(x, y, src, [], 42, 2, 100, path, "changed", True)


def test_offline_checks_reject_misaligned_baselines_and_unmatched_edits(tmp_path):
    labels = np.arange(60) % 2
    sources = np.arange(60)
    folds = list(stock_folds(labels, 42))
    f = folds[0]
    same = f.support[labels[f.support] == 0]
    sources[same[:5]] = sources[f.test[0]]
    expected = expected_rows(labels, sources, {42: folds})
    assert expected[42, f.test[0]][1] == "insufficient_placebo"
    features = np.random.default_rng(42).standard_normal((len(labels), 3))
    trial = evaluate(features, labels, sources, folds, 42, 2, max_iter=100)
    path = tmp_path / "predictions.csv.gz"
    write_predictions(path, {"logistic100": [trial]}, labels)
    with gzip.open(path, "rt") as stream:
        rows = list(csv.DictReader(stream))
    scores = {(42, i): {"prediction": r["original"]} for i, r in enumerate(rows)}

    def replay():
        return read_trial(
            iter(rows),
            "logistic100",
            42,
            2,
            labels,
            sources,
            expected,
            scores,
            trial.fits,
        )

    np.testing.assert_array_equal(replay().predictions, trial.predictions)
    old = rows[0]["original"]
    rows[0]["original"] = str(1 - int(old))
    with pytest.raises(ValueError, match="Stock prediction"):
        replay()
    rows[0]["original"] = old
    i = f.test[0]
    rows[i]["placebo"] = "0 1"
    with pytest.raises(ValueError, match="outside"):
        replay()


def test_exact_runs_count_queries_once_and_require_selected_support():
    x, y, src, folds = example()
    trial = evaluate(x, y, src, folds, 42, 2)
    # 0 sees two matching supports. 6 sees the reversed pair (0, 6).
    # 5 and 10 only see each other in the spare donor pool.
    flags = exact_exposure({42: folds}, src, [(0, 6), (0, 6), (0, 7), (5, 10)])
    assert np.flatnonzero(flags[42][:, 0]).tolist() == [0, 6, 7]
    assert np.flatnonzero(flags[42][:, 1]).tolist() == [0, 6]
    stats = summarize_exact([trial], y, src, flags)
    assert stats["exact_other_source_only_count"] == 1
    assert stats["exact_outside_eligible_count"] == 1
    assert stats["eligible_exact"]["row_seed_count"] == 2
    assert stats["eligible_without_exact"]["row_seed_count"] == 1
    contributions = sum(
        stats[key]["weighted_contribution_pp"]
        for key in ["eligible_exact", "eligible_without_exact"]
    )
    assert stats["all_placebo_minus_targeted_pp"] == pytest.approx(contributions)
