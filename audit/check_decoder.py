"""Optional comparison with datasets.Audio and TorchCodec, using the cached matrices."""

import argparse
import csv
import gzip
import io
import json
import os
from collections import Counter
from importlib.metadata import version

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from audit import encode, fetch


def examples(task, requested=None):
    """Take fixed within-shard positions, or specified global row IDs."""
    _, column, _ = encode.TASKS[task]
    ids, audio, names = [], [], []
    for path, size, sha, _ in fetch.files(task):
        fetch.check(path, size, sha)
        with pq.ParquetFile(path) as shard:
            length = shard.metadata.num_rows
            targets = (0, length // 2, length - 1)
            if requested is not None:
                targets = [
                    i - len(names) for i in requested if 0 <= i - len(names) < length
                ]
                if not targets:
                    names.extend(
                        shard.read(columns=[column], use_threads=False)
                        .column(0)
                        .to_pylist()
                    )
                    continue
            offset = 0
            for batch in shard.iter_batches(
                batch_size=16, columns=[column, "audio"], use_threads=False
            ):
                for target in targets:
                    if offset <= target < offset + len(batch):
                        audio.append(batch.column("audio")[target - offset].as_py())
                        ids.append(len(names) + target - offset)
                offset += len(batch)
                names.extend(batch.column(column).to_pylist())
    return ids, audio, names


def differences(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError("Shape or dtype differs")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Invalid sample or embedding")
    return {
        "values": left.size,
        "unequal": int(np.count_nonzero(left != right)),
        "max_abs": float(np.max(np.abs(left - right))),
    }


def compare_audio(tested, reference):
    """Return one exclusion reason or exact differences on comparable signal values."""
    if tested["sampling_rate"] != reference["sampling_rate"]:
        return "sample_rate"
    left, right = tested["array"], reference["array"]
    if left.shape != right.shape:
        return "shape"
    if left.dtype != right.dtype:
        return "dtype"
    if left.size == 0:
        return "empty"
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return "nonfinite"
    return differences(left, right)


def all_waveforms(task):
    """Stream the complete task through two decoders without running any models."""
    from datasets import Audio
    from torchcodec._core import get_ffmpeg_library_versions

    ffmpeg = get_ffmpeg_library_versions()
    decoder = Audio()
    _, column, count = encode.TASKS[task]
    names = []
    formats, dtypes, excluded = Counter(), Counter(), Counter()
    unequal_rows = []
    values = unequal = 0
    maximum = 0.0
    examples_by_reason = {}
    for path, size, sha, _ in fetch.files(task):
        fetch.check(path, size, sha)
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(
                batch_size=16, columns=[column, "audio"], use_threads=False
            ):
                for row in batch.to_pylist():
                    names.append(row[column])
                    audio = row["audio"]
                    try:
                        info = sf.info(io.BytesIO(audio["bytes"]))
                        formats[
                            f"{info.subtype}/{info.channels}ch/{info.samplerate}Hz"
                        ] += 1
                        tested = encode.decode({"audio": [audio]})["audio"][0]
                        native = decoder.decode_example(audio)
                        reference = {
                            "array": native["array"],
                            "sampling_rate": native["sampling_rate"],
                        }
                    except (RuntimeError, OSError, ValueError) as error:
                        result = f"decode_{type(error).__name__}"
                    else:
                        dtypes[
                            f"{tested['array'].dtype}/{reference['array'].dtype}"
                        ] += 1
                        result = compare_audio(tested, reference)
                    if isinstance(result, str):
                        excluded[result] += 1
                        examples_by_reason.setdefault(result, len(names) - 1)
                        continue
                    values += result["values"]
                    unequal += result["unequal"]
                    maximum = max(maximum, result["max_abs"])
                    if result["unequal"]:
                        unequal_rows.append(
                            {
                                "row": len(names) - 1,
                                "file": names[-1],
                                "subtype": info.subtype,
                                **result,
                            }
                        )
                        examples_by_reason.setdefault("unequal", len(names) - 1)
        print(f"{task} decoded {len(names)}/{count}", flush=True)

    if len(names) != count:
        raise ValueError(f"Expected {count} input clips, got {len(names)}")
    return {
        "dataset": f"mteb/{task}",
        "revision": fetch.REV[task],
        "row_sha256": encode.row_digest(names),
        "rows": count,
        "comparable_rows": count - sum(excluded.values()),
        "excluded_rows_by_reason": dict(excluded),
        "first_row_by_reason": examples_by_reason,
        "unequal_rows": len(unequal_rows),
        "unequal_details": unequal_rows,
        "waveform": {
            "values": values,
            "unequal": unequal,
            "max_abs": maximum if values else None,
        },
        "dtypes_soundfile_datasets": dict(dtypes),
        "formats": dict(formats),
        "ffmpeg": ffmpeg,
        "torchcodec": version("torchcodec"),
        "datasets": version("datasets"),
        "soundfile": version("soundfile"),
        "libsndfile": sf.__libsndfile_version__,
    }


def native_embeddings(name, dataset, metadata):
    from mteb._create_dataloaders import create_dataloader

    loader = create_dataloader(dataset, task_metadata=metadata, input_column="audio")
    return encode.load_model(name).encode(
        loader,
        task_metadata=metadata,
        hf_split="train",
        hf_subset="default",
        show_progress_bar=False,
    )


def check(task):
    import mteb
    from datasets import Audio, Dataset
    from torchcodec._core import get_ffmpeg_library_versions

    ids, audio, names = examples(task)
    dataset = Dataset.from_dict({"audio": audio}).cast_column("audio", Audio())
    formats = Counter()
    comparisons = []
    for i, row in enumerate(audio):
        info = sf.info(io.BytesIO(row["bytes"]))
        formats[f"{info.subtype}/{info.channels}ch/{info.samplerate}Hz"] += 1
        reference = dataset[i]["audio"]
        tested = encode.decode({"audio": [row]})["audio"][0]
        if tested["sampling_rate"] != reference["sampling_rate"]:
            raise ValueError(f"Native sample rate differs for row {ids[i]}")
        comparisons.append(differences(tested["array"], reference["array"]))

    result = {
        "selection": "first, middle (n // 2), last per shard",
        "rows": ids,
        "row_sha256": encode.row_digest([names[i] for i in ids]),
        "formats": dict(formats),
        "waveform": {
            "values": sum(c["values"] for c in comparisons),
            "unequal": sum(c["unequal"] for c in comparisons),
            "max_abs": max(c["max_abs"] for c in comparisons),
        },
        "ffmpeg": get_ffmpeg_library_versions(),
        "torchcodec": version("torchcodec"),
        "datasets": version("datasets"),
        "embeddings": {},
    }
    metadata = mteb.get_task(encode.TASKS[task][0]).metadata
    for name in encode.MODELS:
        path = encode.FEATURES / f"{task}_{name}.npy"
        sidecar = json.loads(path.with_suffix(".json").read_text())
        if sidecar["row_sha256"] != encode.row_digest(names) or sidecar[
            "sha256"
        ] != encode.digest(path):
            raise ValueError(f"Feature identity mismatch for {path.name}")
        saved = np.load(path, allow_pickle=False, mmap_mode="r")[ids]
        reference = native_embeddings(name, dataset, metadata)
        result["embeddings"][name] = {
            "matrix_sha256": sidecar["sha256"],
            **differences(reference, saved),
        }
    return result


def probe_comparison(clips, original, native, seed, protocol, baseline):
    from audit.protocol import supports
    from audit.score import fit_predict

    scores = {"soundfile": [], "datasets": []}
    warnings = {"soundfile": [0, 0], "datasets": [0, 0]}
    flips = [0, 0]
    for fold, train, test in supports(clips, seed, protocol):
        predictions = {}
        for label, x in (("soundfile", original), ("datasets", native)):
            first, _, warned = fit_predict(x, clips.label, train, test, seed, 100)
            second, residual = first, 0
            if warned:
                second, _, residual = fit_predict(
                    x, clips.label, train, test, seed, 500
                )
            predictions[label] = np.stack([first, second])
            scores[label].append(
                [
                    int(np.count_nonzero(prediction == clips.label[test])) / len(test)
                    for prediction in predictions[label]
                ]
            )
            warnings[label][0] += warned
            warnings[label][1] += residual
        for i, row in enumerate(test):
            expected = (seed, protocol, fold, row, *predictions["soundfile"][:, i])
            if next(baseline, None) != list(map(str, expected)):
                raise ValueError(
                    f"Original prediction mismatch at {seed}, {protocol}, row {row}"
                )
        for i in range(2):
            flips[i] += int(
                np.count_nonzero(
                    predictions["soundfile"][i] != predictions["datasets"][i]
                )
            )
    return {
        "seed": seed,
        "protocol": protocol,
        "prediction_changes": flips,
        "warnings": warnings,
        "fold_mean_accuracy": {
            label: [float(np.mean([fold[i] for fold in values])) for i in range(2)]
            for label, values in scores.items()
        },
    }


def sensitivity(task):
    """Re-encode only rows with unequal samples. Keep original matrices unchanged."""
    import mteb
    from datasets import Audio, Dataset

    from audit.protocol import SEEDS, features, load
    from audit.score import OUT

    path = encode.REPORTS / f"decoder_full_{task}.json"
    report = json.loads(path.read_text())
    if report["comparable_rows"] != report["rows"]:
        raise ValueError("Incompatible decoder inputs remain")
    ids = [row["row"] for row in report["unequal_details"]]
    if not ids:
        print(f"{task} has no unequal waveforms", flush=True)
        return
    clips = load(task)
    selected, audio, names = examples(task, ids)
    if (
        selected != ids
        or names != clips.filenames
        or clips.fingerprint != report["row_sha256"]
    ):
        raise ValueError("Full decoder check and probe rows disagree")
    dataset = Dataset.from_dict({"audio": audio}).cast_column("audio", Audio())
    metadata = mteb.get_task(encode.TASKS[task][0]).metadata
    result = {
        "full_check_sha256": encode.digest(path),
        "rows_reencoded": ids,
        "columns": ["max_iter_100", "retry_warnings_at_500"],
        "models": {},
    }
    for name in encode.MODELS:
        original = features(clips, name)
        native = original.copy()
        native[ids] = native_embeddings(name, dataset, metadata)
        delta = differences(original[ids], native[ids])
        stem = f"{task}_{name}"
        baseline_path = OUT / f"{stem}.csv.gz"
        summary = json.loads((OUT / f"{stem}.json").read_text())
        with gzip.open(baseline_path, "rt", newline="") as stream:
            baseline = csv.reader(stream)
            if next(baseline) != [
                "seed",
                "protocol",
                "fold",
                "row",
                "prediction",
                "prediction_500",
            ]:
                raise ValueError("Unexpected baseline header")
            runs = [
                probe_comparison(clips, original, native, seed, p, baseline)
                for seed in SEEDS
                for p in clips.protocols
            ]
            if next(baseline, None) is not None:
                raise ValueError("Unexpected extra baseline rows")
        for observed, expected in zip(runs, summary["runs"], strict=True):
            scores = [expected["accuracy"], expected["accuracy_500"]]
            if (
                observed["seed"] != expected["seed"]
                or observed["protocol"] != expected["protocol"]
                or observed["fold_mean_accuracy"]["soundfile"] != scores
            ):
                raise ValueError(f"Original fold mean mismatch for {stem}")
        result["models"][name] = {
            "baseline_sha256": encode.digest(baseline_path),
            "baseline_rows_verified": len(runs) * len(original),
            "matrix_sha256": encode.digest(encode.FEATURES / f"{task}_{name}.npy"),
            "changed_embedding_rows": int(
                np.count_nonzero(np.any(original != native, axis=1))
            ),
            "reencoded_values": delta,
            "runs": runs,
        }
        print(name, delta, flush=True)
    encode.write_json(encode.REPORTS / f"sensitivity_{task}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=encode.TASKS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--all-waveforms",
        action="store_true",
        help="Compare every waveform and skip embedding recomputation",
    )
    modes.add_argument(
        "--sensitivity",
        action="store_true",
        help="Refit probes after replacing rows identified by --all-waveforms",
    )
    args = parser.parse_args()
    os.environ["TORCH_HOME"] = str(encode.FEATURES / "torch")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["MTEB_AUTO_INSTALL_EXTRAS"] = "0"
    import torch

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    encode.REPORTS.mkdir(parents=True, exist_ok=True)
    for task in [args.task] if args.task else encode.TASKS:
        if args.sensitivity:
            sensitivity(task)
            continue
        if args.all_waveforms:
            result = all_waveforms(task)
            encode.write_json(encode.REPORTS / f"decoder_full_{task}.json", result)
            print(task, result, flush=True)
            continue
        result = check(task)
        encode.write_json(encode.REPORTS / f"decoder_{task}.json", result)
        print(task, result["waveform"], result["embeddings"], flush=True)


if __name__ == "__main__":
    main()
