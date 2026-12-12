"""Synthetic sound files exercise input ordering and checkpoint validation."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from audit import check_decoder, encode


def wav(data):
    buffer = io.BytesIO()
    sf.write(buffer, data, 8000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_native_rate_channel_mean():
    stereo = np.array([[16384, -16384], [8192, 0]], dtype=np.int16)
    sample = encode.decode({"audio": [{"bytes": wav(stereo)}]})["audio"][0]
    assert sample["sampling_rate"] == 8000
    assert sample["array"].dtype == np.float32
    np.testing.assert_array_equal(sample["array"], [0.0, 0.125])
    with pytest.raises(ValueError, match="Empty"):
        encode.decode({"audio": [{"bytes": wav(stereo[:0])}]})


def test_file_identity_is_ordered_and_unique():
    names = ["b.wav", "a.wav"]
    expected = hashlib.sha256(b"b.wav\na.wav\n").hexdigest()
    assert encode.row_digest(names) == expected
    assert encode.row_digest(names[::-1]) != expected
    for bad in ([], ["a", "a"], [""], ["a\nb"]):
        with pytest.raises(ValueError):
            encode.row_digest(bad)


def test_loader_preserves_shard_order_and_hides_labels(tmp_path):
    class SampleValueEncoder:
        embed_dim = 1

        def encode(self, loader, **kwargs):
            assert kwargs["hf_split"] == "train"
            assert set(loader.dataset.features) == {"audio"}
            rows = []
            for batch in loader:
                assert set(batch) == {"audio"}
                rows.extend([[s["array"][0]] for s in batch["audio"]])
            return np.asarray(rows, dtype=np.float32)

    # Cross a 16-clip encoding batch and several unrelated Parquet row groups.
    values = np.arange(19, 0, -1, dtype=np.int16)
    names = [f"{i}.wav" for i in values]
    table = pa.table(
        {
            "audio": [
                {"bytes": wav(np.array([i], dtype=np.int16)), "path": f"{i}.wav"}
                for i in values
            ],
            "filename": names,
            "fold": [1] * len(names),
        }
    )
    path = tmp_path / "toy.parquet"
    pq.write_table(table, path, row_group_size=5)
    metadata = SimpleNamespace(modalities=["audio"], get_modalities=lambda _: ["audio"])
    with pq.ParquetFile(path) as parquet:
        args = SampleValueEncoder(), metadata, parquet, "filename"
        features = encode.encode_shard(*args, names)
        np.testing.assert_array_equal(features[:, 0], values / 32768)
        with pytest.raises(ValueError, match="order changed"):
            encode.encode_shard(*args, names[::-1])

    pq.write_table(table.set_column(1, "filename", [pa.array(names[::-1])]), path)
    with pq.ParquetFile(path) as parquet, pytest.raises(ValueError, match="Audio path"):
        encode.encode_shard(
            SampleValueEncoder(), metadata, parquet, "filename", names[::-1]
        )


def test_cache_requires_matching_provenance_and_payload(tmp_path):
    path = tmp_path / "part.npy"
    features = np.array([[1.0, 2.0]], dtype=np.float32)
    provenance = {"shape": [1, 2], "row_sha256": encode.row_digest(["a.wav"])}
    assert encode.cached(path, provenance) is None
    encode.save(path, features, provenance)
    np.testing.assert_array_equal(encode.cached(path, provenance), features)
    assert encode.cached(path, provenance | {"row_sha256": "changed"}) is None
    path.write_bytes(path.read_bytes()[:-1])
    assert encode.cached(path, provenance) is None


def test_embedding_validation():
    for bad in (
        np.zeros((1, 2), dtype=np.float64),
        np.zeros((2, 1), dtype=np.float32),
        np.array([[0, np.nan]], dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            encode.validate(bad, 1, 2)


def test_decoder_check_tracks_global_rows_across_unequal_shards(tmp_path, monkeypatch):
    shards = []
    for i, size in enumerate((19, 6)):
        names = [f"{i}-{j}" for j in range(size)]
        table = pa.table(
            {"filename": names, "audio": [{"path": name} for name in names]}
        )
        path = tmp_path / f"{i}.parquet"
        pq.write_table(table, path, row_group_size=4)
        shards.append((path, path.stat().st_size, encode.digest(path), ""))
    monkeypatch.setattr(encode.fetch, "files", lambda task: shards)
    rows, audio, names = check_decoder.examples("esc50")
    assert rows == [0, 9, 18, 19, 22, 24]
    assert [a["path"] for a in audio] == [names[i] for i in rows]
    chosen, audio, names = check_decoder.examples("esc50", [20, 23])
    assert chosen == [20, 23]
    assert [a["path"] for a in audio] == ["1-1", "1-4"]
    assert len(names) == 25


def test_decoder_check_counts_tiny_differences():
    original = np.ones(2, dtype=np.float32)
    changed = original.copy()
    changed[1] = np.nextafter(changed[1], np.float32(2))
    result = check_decoder.differences(original, changed)
    assert result["values"] == 2
    assert result["unequal"] == 1
    assert result["max_abs"] == np.finfo(np.float32).eps


def test_full_decoder_check_skips_incompatible_inputs():
    sample = {"array": np.ones(2, dtype=np.float32), "sampling_rate": 16000}
    for reason, changes in (
        ("sample_rate", {"sampling_rate": 8000}),
        ("shape", {"array": np.ones(3, dtype=np.float32)}),
        ("dtype", {"array": np.ones(2, dtype=np.float64)}),
        ("nonfinite", {"array": np.array([0, np.inf], dtype=np.float32)}),
    ):
        assert check_decoder.compare_audio(sample, sample | changes) == reason
    result = check_decoder.compare_audio(sample, sample)
    assert result == {"max_abs": 0.0, "unequal": 0, "values": 2}


def test_sensitivity_comparison_retries_only_warned_arm(monkeypatch):
    from audit import protocol, score

    def fake_fit(x, y, train, test, seed, budget):
        if x[0] and budget == 100:
            return 1 - y[test], 100, 1
        return y[test], 5, 0

    folds = [(1, np.array([0]), np.array([1, 2]))]
    monkeypatch.setattr(protocol, "supports", lambda *args: folds)
    monkeypatch.setattr(score, "fit_predict", fake_fit)
    clips = SimpleNamespace(label=np.array([0, 1, 0]))
    expected = iter(
        [["42", "stock", "1", "1", "1", "1"], ["42", "stock", "1", "2", "0", "0"]]
    )
    result = check_decoder.probe_comparison(clips, [0], [1], 42, "stock", expected)
    assert result["prediction_changes"] == [2, 0]
    assert result["warnings"] == {"soundfile": [0, 0], "datasets": [1, 0]}
    assert result["fold_mean_accuracy"] == {"soundfile": [1, 1], "datasets": [0, 1]}
    with pytest.raises(ValueError, match="prediction mismatch"):
        check_decoder.probe_comparison(clips, [0], [1], 42, "stock", iter([]))
