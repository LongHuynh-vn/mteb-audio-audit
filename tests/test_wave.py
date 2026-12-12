import io
import itertools

import numpy as np
import pytest
import soundfile as sf
from sklearn.model_selection import KFold

from audit.wave import (
    Clip,
    Format,
    adjacent,
    extra_lags,
    hop_cosine,
    nominal,
    pair_data,
    pcm_bytes,
    stock,
)
from audit.wave_protocols import intersection
from audit.wave_provenance import check_fields
from audit.wave_search import (
    BLOCK,
    CHANGES,
    Index,
    anchors,
    block_changes,
    compare,
    decode,
    minimizers,
    minimum_frames,
)


def test_minimizer_matches_direct_windows_with_ties_and_padding():
    rng = np.random.default_rng(42)
    for n in (1, 5, 23, 137):
        x = rng.integers(0, 7, n, dtype=np.uint32)
        for width in range(1, n + 1):
            expected = np.unique(
                [i + x[i : i + width].argmin() for i in range(n - width + 1)]
            )
            np.testing.assert_array_equal(minimizers(x, width), expected)


def test_activity_counts_frame_changes_in_any_channel():
    x = np.zeros((604, 2))
    x[51 : 51 + CHANGES, 1] = np.arange(1, CHANGES + 1)
    x[270:, 0] = 1
    changed = [not np.array_equal(u, v) for u, v in itertools.pairwise(x)]
    expected = [sum(changed[i : i + BLOCK - 1]) for i in range(len(x) - BLOCK + 1)]
    np.testing.assert_array_equal(block_changes(x), expected)
    assert not list(anchors(np.zeros_like(x), 300))
    assert list(anchors(x, 300))


def test_unaligned_interior_boundary_and_other_channel_changes():
    rng = np.random.default_rng(131)
    a = rng.normal(size=(1444, 2))
    b = rng.normal(size=(1290, 2))
    b[33:833] = a[574:1374]
    index = Index()
    assert not index.add(0, a, 8000)
    assert index.add(1, b, 8000) == {0: {541}}
    (match,) = compare(a, b, 541, 800).runs
    assert (match.start_a, match.start_b, match.frames) == (574, 33, 800)
    assert not compare(a, b, 540, 800).runs
    assert not compare(a, b, 541, 801).runs
    b[99, 1] += 1e-12
    assert not compare(a, b, 541, 800).runs
    assert not compare(a, b, len(a), 800).runs
    assert not index.add(2, a[:, :1].copy(), 8000)
    assert not index.add(3, a, 8001)


def test_repeated_tones_multiple_runs_and_negative_lags():
    wave = np.tile(np.arange(20, dtype=float), 200).reshape(-1, 1)
    b = np.roll(wave, 7, axis=0)
    b[1734:1811] = -1
    index = Index()
    index.add(12, wave, 4000)
    offsets = index.add(13, b, 4000)[12]
    assert {-7, 13, -27}.issubset(offsets)
    runs = compare(wave, b, -7, 400).runs
    assert [r.frames for r in runs] == [1727, 2189]
    assert all(r.lag == -7 for r in runs)


def test_constant_region_never_counts_even_at_full_equality():
    x = np.tile([5.0, -2.0], (1000, 1))
    comparison = compare(x, x, 0, 500)
    assert comparison.longest == comparison.span == 1000
    assert not comparison.runs
    assert minimum_frames(11025) == 1103


def test_arbitrary_offset_search_matches_all_lags_by_direct_equality():
    rng = np.random.default_rng(23)
    width = 300
    for _ in range(8):
        a = rng.integers(0, 5, (510, 2)).astype(float)
        b = rng.integers(0, 5, (492, 2)).astype(float)
        p, q = rng.integers(0, 140, 2)
        b[p : p + 315] = a[q : q + 315]
        index = Index()
        index.add(0, a, 3000)
        hits = index.add(1, b, 3000).get(0, set())
        expected = set()
        for lag in range(width - len(b), len(a) - width + 1):
            # Directly enumerate equal stretches. On this noise fixture all
            # stretches of width or more pass the variation check.
            i, j = max(lag, 0), max(-lag, 0)
            n = min(len(a) - i, len(b) - j)
            identical = (a[i : i + n] == b[j : j + n]).all(axis=1)
            if b"\x01" * width in identical.tobytes():
                expected.add(lag)
        assert {lag for lag in hits if compare(a, b, lag, width).runs} == expected


def test_decoder_retains_one_bit_differences():
    data = np.array([[2147483646, 0], [2147483647, 0]], dtype=np.int32)
    out = io.BytesIO()
    sf.write(out, data, 8000, subtype="PCM_32", format="WAV")
    x, rate, subtype = decode(out.getvalue())
    assert rate == 8000 and subtype == "PCM_32"
    np.testing.assert_array_equal(x * 2**31, data)
    assert x[0, 0] != x[1, 0]
    assert pcm_bytes(out.getvalue(), 0, 1) != pcm_bytes(out.getvalue(), 1, 1)


@pytest.mark.parametrize("subtype", ["MS_ADPCM", "IMA_ADPCM"])
def test_compressed_matches_use_decoded_samples(subtype):
    out = io.BytesIO()
    sf.write(out, np.sin(np.arange(44096) * 0.02), 11024, subtype=subtype, format="WAV")
    samples, hz, kind = decode(out.getvalue())
    fmt = Format(hz, 1, len(samples), kind)
    assert not fmt.comparable_bytes(fmt)
    assert np.isfinite(samples).all()


def test_high_cosine_is_separate_from_equality():
    a = np.arange(1600, dtype=float)[:, None]
    b = 0.99 * a[800:]
    assert hop_cosine(a, b, 800) == pytest.approx(1.0)
    assert not compare(a, b, 800, 800).runs
    assert hop_cosine(a, b * 0, 800) is None


def test_split_matches_carried_sampler_on_uneven_folds():
    clips = [Clip(f"{i}.wav", i, i % 3, 1) for i in range(101)]
    previous = None
    for (pool, held), (_, support, actual) in zip(
        KFold(5, shuffle=True, random_state=42).split(clips), stock(clips), strict=True
    ):
        if previous is None:
            previous = list(range(len(pool)))
        np.random.RandomState(42).shuffle(previous)
        wanted = []
        for i in pool[previous]:
            if sum(clips[j].label == clips[i].label for j in wanted) < 8:
                wanted.append(i)
        assert wanted == support
        assert actual == held.tolist()


def test_direct_checks_and_orientation():
    clips = [
        Clip("1-2-3-9.wav", 1, 2, 1, 1.0, 5.0),
        Clip("1-2-3-10.wav", 1, 2, 1, 1.5, 5.5),
    ]
    assert adjacent(*clips) and nominal(*clips)
    assert not adjacent(clips[0], Clip("1-2-4-10.wav", 1, 2, 1, 1.5, 5.5))
    fmt = [Format(8000, 1, 32000, "PCM_16")] * 2
    lags = extra_lags(clips, fmt, set(), [(0, 1)])[0, 1]
    assert lags == {4000, 15999, 16000, 16001}
    x = np.arange(48000, dtype=float)[:, None]
    tests = {(0, 1, t): compare(x[:32000], x[16000:], t, 800) for t in lags}
    row = pair_data(1, 0, clips, fmt, tests, {(0, 1): tests[0, 1, 16000].runs})
    assert row["timestamp_lag"] == -4000
    assert not row["timestamp_near_50ms"]
    assert row["active_lags"] == "-16000" and row["hop_equal"] == 16000
    assert row["shifted_max_longest"] == 0


def test_release_comparison_includes_endpoints():
    assert check_fields(
        {"fold": 1, "start": 1.5, "end": 5.5},
        {"fold": "1", "start": "1.5", "end": "5.4"},
    ) == ["end"]
    with pytest.raises(KeyError):
        check_fields({}, {"start": "1.5"})


def test_sensitivity_and_read_only_queries():
    x = np.zeros((800, 1))
    x[0, 0] = 0.1
    assert not list(anchors(x, 800))
    index = Index(changes=1)
    index.add(0, x, 8000)
    assert index.add(1, x, 8000, store=False) == {0: {0}}
    assert index.add(2, x, 8000, store=False) == {0: {0}}
    assert not compare(x, x, 0, 800).runs
    assert compare(x, x, 0, 800, changes=1).runs[0].changed_frames == 1


def test_protocol_counts_pairs_test_rows_and_sources_separately():
    rows = [Clip(str(i), 5, label, 1) for i, label in enumerate([1, 1, 2])]
    links = [{1, 2}, {0}, {0}]
    folds = [([1, 2], [0]), ([0], [1, 2])]
    assert intersection(rows, links, folds) == {
        "pairs": 4,
        "test_rows": 3,
        "same_label_test_rows": 2,
        "test_sources": 1,
        "same_source_test_rows": 3,
    }
    with pytest.raises(ValueError):
        intersection(rows, links, [([1, 2], [0])])
