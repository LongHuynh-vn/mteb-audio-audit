"""Offline movement checks for the MAEB membership and grouping audit."""

import csv
import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from audit import scope
from audit import scope_gtzan as gt
from audit import scope_hub as hub
from audit.protocol import SEEDS


def test_maeb_inventory():
    tasks, variants = scope.tasks_and_membership()
    assert [v["tasks"] for v in variants.values()] == [30, 19]
    assert len(tasks) == 11
    assert {k for k, t in tasks.items() if not t.is_cross_validation} == {
        "CommonLanguageAgeDetection"
    }
    assert all(t.samples_per_label == 8 for t in tasks.values())
    for name, v in variants.items():
        names = [task for group in v["by_type"].values() for task in group]
        assert len(set(names)) == len(names) == v["tasks"]
        assert not {"ESC50", "UrbanSound8k"}.intersection(names)
        assert ("UrbanSound8KT2ARetrieval" in names) == (name == "MAEB(v1)")
    assert len(tasks["SIBFLEURS"].hf_subsets) == 102
    assert len(tasks["MInDS14"].hf_subsets) == 12


def test_ranges_do_not_fall_back_to_full_get(monkeypatch):
    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = 200
    monkeypatch.setattr(hub.SESSION, "get", lambda *a, **kw: response)
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    with pytest.raises(ValueError, match="Unexpected response"):
        hub.fetch("https://example.invalid", (1, 3, 200))
    response.raw.read.assert_not_called()
    response.status_code = 206
    response.headers = {"Content-Range": "bytes 1-3/200"}
    with pytest.raises(ValueError, match="Unexpected response"):
        hub.fetch("https://example.invalid", (1, 3, 200))
    response.raw.read.assert_not_called()
    with pytest.raises(ValueError, match="Invalid metadata"):
        hub.fetch("https://example.invalid", (0, hub.LIMIT + 1, hub.LIMIT + 1))


@pytest.mark.parametrize(
    "changes", [{"gated": "manual"}, {"private": True}, {"sha": "other"}]
)
def test_gating_and_pin(monkeypatch, tmp_path, changes):
    monkeypatch.setattr(hub, "CACHE", tmp_path)
    card = {"id": "example", "sha": "pin", "gated": False, "private": False} | changes
    (tmp_path / "test.json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="public, ungated"):
        hub.card("test", "example", "pin")


def test_exact_projection_skips_waveform_chunks(monkeypatch, tmp_path):
    stream = io.BytesIO()
    table = pa.table(
        {
            "audio": [{"bytes": b"x" * 5000, "path": f"{i}.wav"} for i in range(3)],
            "label": [0, 1, 2],
        }
    )
    pq.write_table(table, stream, row_group_size=2, write_statistics=False)
    buf = stream.getvalue()
    metadata = pq.read_metadata(io.BytesIO(buf))
    spans = []
    for i in range(metadata.num_row_groups):
        chunk = metadata.row_group(i).column(0)
        assert chunk.path_in_schema == "audio.bytes"
        start = chunk.dictionary_page_offset or chunk.data_page_offset
        spans.append((start, start + chunk.total_compressed_size))
    monkeypatch.setattr(hub, "CACHE", tmp_path)

    def read(url, byte_range):
        start, end, total = byte_range
        assert total == len(buf)
        assert all(end <= a or start >= b for a, b in spans)
        return buf[start:end]

    monkeypatch.setattr(hub, "fetch", read)
    data = hub.MetadataFile(
        {"id": "example", "sha": "pin"},
        {"rfilename": "train.parquet", "size": len(buf)},
    )
    assert data.read_columns(["audio.path", "label"]) == [
        {"audio.path": f"{i}.wav", "label": i} for i in range(3)
    ]
    with pytest.raises(ValueError, match="Refusing audio"):
        data.read_columns(["audio.bytes"])


def test_group_counts_use_selected_support_and_ignore_missing():
    train = [{"x": None, "y": 1}, {"x": 0, "y": 0}, {"x": 0, "y": 1}, {"x": 1, "y": 1}]
    test = [{"x": None, "y": 1}, {"x": 0, "y": 1}, {"x": 1, "y": 1}, {"x": -1, "y": 1}]
    runs = [
        {"support": [0, 1, 2], "test": [0, 1, 2, 3]},
        {"support": [1], "test": [0, 1, 2, 3]},
    ]
    counts = scope.overlap(train, test, runs, "x", "y")
    assert counts == {
        "test_groups": 2,
        "queries": 8,
        "missing": 4,
        "shared": 2,
        "same_label": 1,
    }


def test_utterance_suffix_and_embedded_underscores():
    rows = [
        {"file": "Ses01M_impro01_F010.wav", "gender": "Female"},
        {"file": "Ses01M_impro01_M011.wav", "gender": "Male"},
    ]
    scope.groups("IEMOCAPGender", rows)
    assert rows[0]["speaker"] != rows[1]["speaker"]
    assert rows[0]["dialogue"] == rows[1]["dialogue"]
    filename = "id12345_ab_cd-ef_gh_00001"
    rows = [{"file": filename, "audio.path": filename + ".flac"}]
    scope.groups("VoxCelebSA", rows)
    assert rows[0]["video"] == "ab_cd-ef_gh"


def test_audio_dependent_filter_never_uses_unfiltered_rows():
    task = SimpleNamespace(metadata=SimpleNamespace(name="VoxPopuliLanguageID"))
    with pytest.raises(ValueError, match="decoded audio"):
        scope.prepare(task, {"train": [{"language": 0}]})


def test_sturm_components():
    fp = gt.components(gt.FINGERPRINT)
    rec = gt.components(gt.FINGERPRINT + gt.RECORDING)
    assert (len(set(fp)), len(set(rec))) == (950, 931)
    assert fp[658] == fp[916]
    assert fp[747] == fp[780] != fp[748]
    assert rec[747] == rec[780] == rec[748]


def test_exact_waveform_census_distinguishes_full_partial_and_silence(
    monkeypatch, tmp_path
):
    rng = np.random.default_rng(42)
    a = rng.standard_normal((2400, 1))
    b = rng.standard_normal((2400, 1))
    b[:1600] = a[800:]
    blank = np.zeros_like(a)
    waves = [a, a, b, blank, blank, blank]

    def synthetic(paths, rows, wanted=None):
        for i, x in enumerate(waves):
            if wanted is None or i in wanted:
                yield i, (x, 8000, "DOUBLE", x.tobytes())

    monkeypatch.setattr(gt, "waveforms", synthetic)
    monkeypatch.setattr(gt, "DIRECTORY", tmp_path)
    details, pairs, _ = gt.exact_matches([], [])
    assert [r["full_group"] for r in details] == [0, 0, 2, 3, 3, 3]
    assert sum(m["full"] for m in pairs) == 4
    partial = [r for m in pairs if not m["full"] for r in m["runs"]]
    assert [r["frames"] for r in partial] == [1600, 1600]
    assert all(not m["runs"] for m in pairs if m["a"] >= 3)


def test_selected_gtzan_intersections_and_support_order():
    with (gt.OUT / "gtzan_rows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    data = json.loads((gt.OUT / "gtzan_splits.json").read_text())
    assert len(rows) == 1000 and set(map(int, data)) == set(SEEDS)
    tasks, _ = scope.tasks_and_membership()
    for seed, folds in data.items():
        assert scope.splits(tasks["GTZANGenre"], rows, int(seed)) == folds
        assert sorted(i for f in folds for i in f["test"]) == list(range(1000))
        assert all(
            len(set(f["support"])) == 80
            and not set(f["test"]).intersection(f["support"])
            for f in folds
        )
    for field, n in zip(gt.GT_GROUPS, [428, 15, 10, 15], strict=True):
        assert scope.overlap(rows, rows, data["42"], field, "label")["shared"] == n


def test_integer_pcm_and_soundfile_agree():
    import wave
    from hashlib import sha256

    pcm = np.array([-32768, -1, 0, 1, 32767], dtype="<i2")
    raw = io.BytesIO()
    with wave.open(raw, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(22050)
        target.writeframes(pcm.tobytes())
    x, rate, fmt, digest = gt.checked_decode(raw.getvalue())
    assert (rate, fmt) == (22050, "PCM_16")
    assert digest == sha256(pcm.tobytes()).hexdigest()
    np.testing.assert_array_equal(x[:, 0] * 32768, pcm)


def test_published_stats_and_coverage():
    data = json.loads((gt.OUT / "maeb.json").read_text())
    assert data["mteb"] == scope.PIN
    tasks = data["classification"]
    assert set(tasks) == set(scope.COLUMNS)
    flagged = {
        k
        for k, t in tasks.items()
        for v in t["upstream_stats"].values()
        if v["samples"] > v["unique_audios"]
    }
    assert flagged == {
        "GTZANGenre",
        "VoxCelebSA",
        "CREMA_D",
        "BeijingOpera",
        "SIBFLEURS",
    }
    skipped = [
        name
        for name, t in tasks.items()
        for s in t["subsets"]
        if s["status"] != "selected"
    ]
    assert skipped == ["VoxPopuliLanguageID"]
    assert tasks["VoxPopuliLanguageID"]["subsets"][0]["available_paths"] == 0
    assert tasks["VoxCelebSA"]["subsets"][0]["class_sizes"] == [23, 168, 737, 2521]
    assert (
        tasks["CommonLanguageAgeDetection"]["subsets"][0]["support_sizes"] == [53] * 10
    )
    assert tasks["SIBFLEURS"]["overlap"]["filename"]["shared"] == 1
    assert tasks["IEMOCAPGender"]["overlap"]["speaker"]["shared"] == 8565


def test_repeated_support_is_one_test_hit():
    from audit.scope_repeats import selected_events

    pairs = [
        {"rows": [0, 1], "same_label": False},
        {"rows": [0, 2], "same_label": True},
    ]
    assert selected_events(pairs, [{"fold": 1, "support": [1, 2], "test": [0]}]) == {
        "test_rows": 1,
        "pairs": [
            {"fold": 1, "test": 0, "support": 1, "same_label": False},
            {"fold": 1, "test": 0, "support": 2, "same_label": True},
        ],
    }
    assert (
        selected_events(pairs, [{"fold": 1, "support": [3], "test": [0]}])["test_rows"]
        == 0
    )


def test_gtzan_pair_manifest_reconstructs_exposure():
    from collections import defaultdict
    from itertools import combinations

    with (gt.OUT / "gtzan_rows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (gt.OUT / "gtzan_pcm.csv").open() as stream:
        hashes = list(csv.DictReader(stream))
    data = json.loads((gt.OUT / "gtzan_audio.json").read_text())
    splits = json.loads((gt.OUT / "gtzan_splits.json").read_text())
    matches = {(m["a"], m["b"]): m for m in data["confirmed_pairs"]}
    assert len(matches) == 17
    full = {key for key, v in matches.items() if v["full"]}
    assert len(full) == 14
    for field in ("sha256_s16le", "sha256_f64le"):
        groups = defaultdict(list)
        for i, (tag, r) in enumerate(zip(hashes, rows, strict=True)):
            assert (
                int(tag["row"]) == i
                and tag["rate"] == "22050"
                and tag["channels"] == "1"
            )
            key = tag[field]
            groups[key].append(i)
            assert int(r["pcm_group"]) == int(tag["full_group"]) == groups[key][0]
        assert len(groups) == 986
        assert {pair for v in groups.values() for pair in combinations(v, 2)} == full
    for (a, b), m in matches.items():
        assert rows[a]["sturm_fingerprint_group"] == rows[b]["sturm_fingerprint_group"]
        for span in m["runs"]:
            assert span["frames"] >= 2205
            assert span["changed_frames"] >= 32
            assert span["start_a"] + span["frames"] <= int(hashes[a]["frames"])
            assert span["start_b"] + span["frames"] <= int(hashes[b]["frames"])
    for seed, folds in splits.items():
        events = set()
        for f in folds:
            support, test = set(f["support"]), set(f["test"])
            for i, j in matches:
                for a, b in [(i, j), (j, i)]:
                    if a in test and b in support:
                        events.add((f["fold"], a, b, (i, j) in full))
        reported = data["selected"][seed]
        assert events == {
            (e["fold"], e["test"], e["support"], e["full"]) for e in reported["pairs"]
        }
        assert reported["test_rows"] == len({e[1] for e in events})
        assert reported["full_test_rows"] == len({e[1] for e in events if e[-1]})
    assert data["selected"]["42"]["full_test_rows"] == 3
    assert data["selected"]["9"]["test_rows"] == 0
    assert len(data["seed42_checks"]) == 15
    assert sum(c["reported_fingerprint"] for c in data["seed42_checks"]) == 10
    assert not any(c["control"]["longest_active_frames"] for c in data["seed42_checks"])


def test_voxpopuli_filter_uses_actual_boundaries():
    from datasets import Dataset

    from audit.scope_repeats import vox_filter

    task = scope.tasks_and_membership()[0]["VoxPopuliLanguageID"]
    waves = [
        np.zeros(499),
        np.zeros(500),
        np.ones(1000),
        np.full(750, np.inf),
        np.full(750, np.nan),
    ]
    rows = Dataset.from_list(
        [{"raw_row": i, "audio": {"array": x}} for i, x in enumerate(waves)]
    )
    assert vox_filter(task, rows) == [1, 2]


def test_all_selected_maeb_configurations_are_accounted_for():
    tasks = json.loads((gt.OUT / "maeb.json").read_text())["classification"]
    checked = [
        (name, s["subset"])
        for name, task in tasks.items()
        for s in task["subsets"]
        if s["status"] == "selected"
    ]
    assert len(set(checked)) == 122
    vox = json.loads((gt.OUT / "voxpopuli.json").read_text())
    assert vox["dataset"] == tasks["VoxPopuliLanguageID"]["dataset"]
    assert vox["rows"] == vox["raw_rows"] == vox["unique_waveforms"] == 500
    assert vox["dropped_rows"] == vox["confirmed_pairs"] == []
    assert set(map(int, vox["selected"])) == set(SEEDS)
    for replay in vox["selected"].values():
        assert replay["verified_folds"] == 5 and replay["support_sizes"] == [40] * 5
        assert replay["test_rows"] == 0 and replay["pairs"] == []


def test_complete_clip_matches_against_metadata_and_all_seed_replays():
    reports = json.loads((gt.OUT / "repeats.json").read_text())
    tasks = json.loads((gt.OUT / "maeb.json").read_text())["classification"]
    counts = {
        "SIBFLEURS": [1, 1, 1, 2, 1, 2, 2, 1, 2, 2, 2],
        "CREMA_D": [0] * 11,
        "BeijingOpera": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        "VoxCelebSA": [0] * 11,
    }
    assert set(counts) == set(reports)
    for name, r in reports.items():
        subset = next(s for s in tasks[name]["subsets"] if s["subset"] == r["subset"])
        assert r["selected"]["42"]["split_sha256"] == subset["split_sha256"]
        assert r["rows"] == subset["train_rows"]
        assert r["unique_waveforms"] == r["published_unique"]
        assert len(r["confirmed_pairs"]) == r["rows"] - r["unique_waveforms"]
        for pair in r["confirmed_pairs"]:
            assert pair["nonconstant"] and pair["identical_samples"]
            assert pair["same_label"] == (pair["labels"][0] == pair["labels"][1])
            assert pair["same_label"] == (name in {"VoxCelebSA", "BeijingOpera"})
            assert pair["identical_file_bytes"] == (name != "BeijingOpera")
        assert set(map(int, r["selected"])) == set(SEEDS)
        for seed, n in zip(SEEDS, counts[name], strict=True):
            result = r["selected"][str(seed)]
            assert result["verified_folds"] == 5
            assert result["test_rows"] == n == len({p["test"] for p in result["pairs"]})
    urdu = reports["SIBFLEURS"]
    assert urdu["subset"] == "urd_Arab"
    assert urdu["selected"]["42"]["pairs"] == [
        {"fold": 2, "test": 90, "support": 97, "same_label": False}
    ]
    assert urdu["confirmed_pairs"][0]["frames"] == 180480
