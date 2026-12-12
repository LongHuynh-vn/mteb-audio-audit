import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from audit.fetch import check
from audit.protocol import Clips, features, supports
from audit.purge import link_sources, purge
from audit.score import paired_interval
from audit.verify import validate_fold


def test_frozen_metadata_matches_upstream_requirements():
    local = tomllib.loads(Path("pyproject.toml").read_text())
    upstream = tomllib.loads(Path(".local/upstream/pyproject.toml").read_text())[
        "project"
    ]
    (metadata,) = local["tool"]["uv"]["dependency-metadata"]
    for field in ("name", "version", "requires-python"):
        assert metadata[field] == upstream[field]
    assert metadata["requires-dist"] == upstream["dependencies"]


def toy():
    # A growing and shrinking candidate pool, with distinct rows from a shared source.
    n = 122
    fold = np.repeat([1, 2, 3, 4, 5], [12, 30, 30, 20, 30])
    return Clips(
        "esc50",
        list(map(str, range(n))),
        np.arange(n) % 2,
        np.arange(n) // 3,
        fold,
        [{}] * n,
    )


@pytest.mark.parametrize("protocol", ["stock", "reset5", "supplied", "group5"])
def test_query_partition_and_quota(protocol):
    c = toy()
    seen = []
    for fold, a, b in supports(c, 42, protocol):
        assert len(set(a)) == 16
        assert np.bincount(c.label[a]).tolist() == [8, 8]
        assert not set(a).intersection(b)
        if protocol == "supplied":
            assert np.all(c.fold[b] == fold)
        if protocol == "group5":
            assert not set(c.source[a]).intersection(c.source[b])
        seen.extend(b)
    assert sorted(seen) == list(range(122))


def test_seed_carryover_is_preserved_only_for_stock():
    c = toy()
    history = list(supports(c, 42, "stock"))
    reset = list(supports(c, 42, "reset5"))
    for i, ((_, a, b), (_, x, y)) in enumerate(zip(history, reset, strict=True)):
        np.testing.assert_array_equal(b, y)
        assert np.array_equal(a, x) == (i == 0)


def test_purge_skips_by_source_and_keeps_remaining_rank_order():
    c = toy()
    _, a, b = next(supports(c, 42, "supplied"))
    c.source[a[0]] = c.source[b[0]]
    clean = purge(c, 1, 42)
    assert a[0] not in clean and len(clean) == len(a)
    assert not set(c.source[clean]).intersection(c.source[b])
    assert [i for i in clean if i in a] == a[1:].tolist()


def test_linked_sources_propagate_across_clips_and_multiple_edges():
    ids = np.array([11, 12, 12, 13, 14, 17])
    edges = [(1, 3), (4, 3), (0, 2), (4, 3)]
    for order in [edges, reversed(edges)]:
        np.testing.assert_array_equal(
            link_sources(ids, order), [11, 11, 11, 11, 11, 17]
        )


def test_quota_failure_is_fatal():
    c = toy()
    c.label[:3] = 2
    with pytest.raises(ValueError, match="support"):
        list(supports(c, 42, "supplied"))


def test_bad_files_and_wrong_feature_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ".local/features"
    root.mkdir(parents=True)
    file = root / "esc50_yamnet.npy"
    np.save(file, np.zeros((122, 1024), dtype=np.float32))
    meta = {
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "row_sha256": toy().fingerprint,
    }
    file.with_suffix(".json").write_text(json.dumps(meta))
    c = toy()
    c.filenames.reverse()
    with pytest.raises(ValueError, match="alignment"):
        features(c, "yamnet")
    with pytest.raises(ValueError, match="Size"):
        check(file, 3, meta["sha256"])
    with pytest.raises(ValueError, match="Hash"):
        check(file, file.stat().st_size, "0" * 64)


def test_independent_manifest_check_rejects_leaks_and_quota_shift():
    labels = [0] * 12 + [1] * 12
    a = list(range(8)) + list(range(12, 20))
    validate_fold(a, [9, 20], labels, 2)
    with pytest.raises(ValueError, match="held-out"):
        validate_fold(a, [0, 20], labels, 2)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_fold(a[:-1] + [0], [9, 20], labels, 2)
    with pytest.raises(ValueError, match="quotas"):
        validate_fold(a[:-1] + [8], [9, 20], labels, 2)


def test_source_interval_preserves_dependent_rows():
    sources = np.array([0, 0, 1, 1, 1])
    deltas = np.array([1, -1, 1, -1, 0])
    assert paired_interval(deltas, sources, repeats=500) == [0.0, 0.0]
