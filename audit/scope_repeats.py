"""Verify full clips in the other flagged tasks and check the VoxPopuli filter."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations

import numpy as np
from pyarrow.parquet import ParquetFile

from audit.protocol import SEEDS
from audit.scope import COLUMNS, OUT, ROOT, prepare, splits, tasks_and_membership
from audit.scope_hub import CACHE, card, projection, verified_shard
from audit.wave_search import decode

# Check only the one SIBFLEURS subset with a known filename collision.
SOURCES = {
    "SIBFLEURS": ("urd_Arab", "train", 38_889_484),
    "BeijingOpera": ("default", "train", 51_980_642),
    "CREMA_D": ("default", "train", 605_785_074),
    "VoxCelebSA": ("default", "test", 520_664_380),
}


def selected_events(pairs, folds):
    events = []
    for f in folds:
        support, held = set(f["support"]), set(f["test"])
        for pair in pairs:
            i, j = pair["rows"]
            for u, v in [(i, j), (j, i)]:
                if u in held and v in support:
                    events.append(
                        {
                            "fold": f["fold"],
                            "test": u,
                            "support": v,
                            "same_label": pair["same_label"],
                        }
                    )
    return {"test_rows": len({e["test"] for e in events}), "pairs": events}


def clip_bytes(paths, raw, keep):
    """Align the projection to the full file before filtering or grouping."""
    i = 0
    for path in paths:
        for batch in ParquetFile(path).iter_batches(batch_size=16, use_threads=False):
            for row in batch.to_pylist():
                audio = row.pop("audio")
                row["audio.path"] = audio["path"]
                if any(row[key] != value for key, value in raw[i].items()):
                    raise ValueError(f"Metadata and full file differ at row {i}")
                if i in keep:
                    yield i, audio["bytes"]
                i += 1
    if i != len(raw):
        raise ValueError("Unexpected raw row count")


def complete_pairs(paths, raw, rows, label):
    """Nominate candidates by waveform digest, then check every sample."""
    selected = {r["raw_row"]: i for i, r in enumerate(rows)}
    if len(selected) != len(rows):
        raise ValueError("Unexpected row duplication during preprocessing")
    buckets = defaultdict(list)
    for i, buf in clip_bytes(paths, raw, selected):
        signal, rate, _ = decode(buf)
        key = (
            signal.shape,
            rate,
            hashlib.sha256(signal.astype("<f8", copy=False)).digest(),
        )
        buckets[key].append(i)
    if sum(map(len, buckets.values())) != len(rows):
        raise ValueError("Missing selected audio")
    matched = {i for ids in buckets.values() if len(ids) > 1 for i in ids}
    clips = dict(clip_bytes(paths, raw, matched))
    pairs = []
    for ids in buckets.values():
        for i, j in combinations(ids, 2):
            a, rate_a, fmt_a = decode(clips[i])
            b, rate_b, fmt_b = decode(clips[j])
            if rate_a != rate_b or not np.array_equal(a, b):
                raise ValueError("Waveform grouping and sample equality disagree")
            indices = [selected[i], selected[j]]
            labels = [rows[k][label] for k in indices]
            pairs.append(
                {
                    "raw_rows": [i, j],
                    "rows": indices,
                    "labels": labels,
                    "same_label": labels[0] == labels[1],
                    "identical_file_bytes": clips[i] == clips[j],
                    "identical_samples": True,
                    "frames": len(a),
                    "channels": a.shape[1],
                    "sample_rate": rate_a,
                    "formats": [fmt_a, fmt_b],
                    "nonconstant": bool(np.ptp(a, axis=0).max()),
                }
            )
    return len(buckets), pairs


def verify_folds(task, subset, rows, seed, folds):
    """Trace the pinned evaluator after the task's metadata transformation."""
    from datasets import Dataset, DatasetDict

    from audit.replay import Cached

    instance = type(task)(seed=seed)
    data = DatasetDict(
        train=Dataset.from_dict(
            {
                "audio": list(range(len(rows))),
                task.label_column_name: [r[task.label_column_name] for r in rows],
            }
        )
    )
    instance.dataset = data if subset == "default" else {subset: data}
    instance.data_loaded = True
    model = Cached(np.arange(len(rows))[:, None], False)
    seen = []

    def observe(train, valid, x_train, x_test, **kwargs):
        fold = folds[len(seen)]
        for split, embeddings, key in [
            (train, x_train, "support"),
            (valid, x_test, "test"),
        ]:
            if list(split["audio"]) != fold[key] or list(embeddings[:, 0]) != fold[key]:
                raise ValueError(f"{subset} seed {seed} {key} order differs")
        seen.append(fold["fold"])
        return {"accuracy": 0.0}, []

    instance._run_experiment = observe
    instance.evaluate(
        model, split="train", subsets_to_run=[subset], encode_kwargs={}, num_proc=1
    )
    if len(seen) != 5 or model.calls != 1:
        raise ValueError("Unexpected fold or encoding count")
    return len(seen)


def trace_seeds(task, subset, rows, pairs):
    selected = {}
    for seed in SEEDS:
        folds = splits(task, rows, seed)
        selected[seed] = selected_events(pairs, folds)
        selected[seed]["verified_folds"] = verify_folds(task, subset, rows, seed, folds)
        selected[seed]["support_sizes"] = [len(f["support"]) for f in folds]
        selected[seed]["split_sha256"] = hashlib.sha256(
            json.dumps(folds, separators=(",", ":")).encode()
        ).hexdigest()
    return selected


def census(task):
    name = task.metadata.name
    subset, split, expected = SOURCES[name]
    ds = task.metadata.dataset
    dataset = card(name, ds["path"], ds["revision"])
    raw, manifest = projection(dataset, subset, split, COLUMNS[name])
    if sum(d["size"] for d in manifest) != expected:
        raise ValueError("Unexpected source size")
    info = {s["rfilename"]: s for s in dataset["siblings"]}
    directory = CACHE / (subset if name == "SIBFLEURS" else name)
    paths = [verified_shard(dataset, info[d["file"]], directory) for d in manifest]
    marked = [dict(row, raw_row=i) for i, row in enumerate(raw)]
    rows = prepare(task, {split: marked})[task.train_split]
    unique, pairs = complete_pairs(paths, raw, rows, task.label_column_name)
    published = json.loads(
        (ROOT / f"mteb/descriptive_stats/AudioClassification/{name}.json").read_text()
    )["train"]
    if subset != "default":
        published = published["hf_subset_descriptive_stats"][subset]
    selected = trace_seeds(task, subset, rows, pairs)
    return {
        "dataset": ds,
        "subset": subset,
        "raw_split": split,
        "raw_rows": len(raw),
        "rows": len(rows),
        "published_unique": published["audio_statistics"]["unique_audios"],
        "unique_waveforms": unique,
        "confirmed_pairs": pairs,
        "selected": selected,
    }


def vox_filter(task, data):
    """Use the task's row-wise finite-sample and length checks without a proxy."""
    from datasets import DatasetDict

    instance = type(task)()
    instance.dataset = DatasetDict(train=data)
    instance.dataset_transform()
    return list(instance.dataset["train"].select_columns(["raw_row"])["raw_row"])


def voxpopuli(task, *, native=False):
    """Check all clips of the extra task whose transform needs decoded audio."""
    import io
    from itertools import batched

    import soundfile as sf
    from datasets import Dataset

    name = task.metadata.name
    ds = task.metadata.dataset
    dataset = card(name, ds["path"], ds["revision"])
    raw, manifest = projection(dataset, "default", "train", COLUMNS[name])
    if len(manifest) != 1 or manifest[0]["size"] != 163_740_442:
        raise ValueError("Unexpected VoxPopuli shard")
    source = next(
        s for s in dataset["siblings"] if s["rfilename"] == manifest[0]["file"]
    )
    path = verified_shard(dataset, source, CACHE / name)
    with_ids = [dict(row, raw_row=i) for i, row in enumerate(raw)]
    if native:
        # Keep the original Arrow audio feature and its native Datasets decoder.
        import pyarrow as pa

        keep = []
        pos = 0
        for batch in ParquetFile(path).iter_batches(batch_size=8, use_threads=False):
            data = Dataset(pa.Table.from_batches([batch])).add_column(
                "raw_row", list(range(pos, pos + len(batch)))
            )
            keep.extend(vox_filter(task, data))
            pos += len(batch)
        if pos != len(raw):
            raise ValueError("Missing native VoxPopuli rows")
    else:
        keep = []
        for batch in batched(clip_bytes([path], raw, range(len(raw))), 8):
            inputs = []
            for i, buf in batch:
                x, rate = sf.read(io.BytesIO(buf), dtype="float32")
                if rate != 16000 or x.ndim != 1:
                    raise ValueError("Expected 16 kHz mono VoxPopuli")
                inputs.append({"raw_row": i, "audio": {"array": x}})
            keep.extend(vox_filter(task, Dataset.from_list(inputs)))
    rows = [with_ids[i] for i in keep]
    unique, pairs = complete_pairs([path], raw, rows, task.label_column_name)
    selected = trace_seeds(task, "default", rows, pairs)
    result = {
        "dataset": ds,
        "raw_rows": len(raw),
        "rows": len(rows),
        "dropped_rows": sorted(set(range(len(raw))) - set(keep)),
        "unique_waveforms": unique,
        "confirmed_pairs": pairs,
        "selected": selected,
    }
    return json.dumps(result, indent=2) + "\n"


def main():
    from datasets import disable_progress_bars

    disable_progress_bars()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-voxpopuli-decoder",
        action="store_true",
        help="Verify the archived filter and splits with native TorchCodec decoding.",
    )
    args = parser.parse_args()
    tasks, _ = tasks_and_membership()
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / "voxpopuli.json"
    result = voxpopuli(
        tasks["VoxPopuliLanguageID"], native=args.check_voxpopuli_decoder
    )
    if args.check_voxpopuli_decoder:
        if result != file.read_text():
            raise ValueError("VoxPopuli filter or split replay differs")
        print("Native VoxPopuli filter and split replay agree")
        return
    file.write_text(result)
    report = {}
    for name in SOURCES:
        report[name] = census(tasks[name])
        print(
            name,
            report[name]["unique_waveforms"],
            report[name]["selected"][42]["test_rows"],
            flush=True,
        )
    (OUT / "repeats.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
