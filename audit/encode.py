"""Extract two pinned MTEB audio representations. Run from the repository root."""

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from audit import fetch

UPSTREAM = Path(".local/upstream")
MTEB_REV = "b3cba989d99f334fc076b3153e46172607e10535"
FEATURES = Path(".local/features")
REPORTS = Path("results/encoders")
TASKS = {
    "esc50": ("ESC50", "filename", 2000),
    "urbansound8K": ("UrbanSound8k", "slice_file_name", 8732),
}
MODELS = {
    "yamnet": (
        1024,
        "https://github.com/w-hc/torch_audioset/releases/download/v0.1/yamnet.pth",
        "620b5feb079a97f7c884427f66cf9b281dca0725f46828eb019d01cacb7ae968",
    ),
    "vggish": (
        128,
        "https://github.com/w-hc/vggish/releases/download/v0.1/vggish_orig.pth",
        "39864cf0708c26379fb2727b9146ca3b13f8500a7124ad1d9ac34b9afe8432c0",
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def row_digest(names):
    if (
        not names
        or len(set(names)) != len(names)
        or any(not name or "\n" in name for name in names)
    ):
        raise ValueError("Missing or repeated clip identifier")
    return hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()


def decode(batch):
    """Preserve native sample rate and reduce channels like datasets Audio['array']."""
    items = []
    for row in batch["audio"]:
        samples, rate = sf.read(
            io.BytesIO(row["bytes"]), dtype="float32", always_2d=True
        )
        if not len(samples) or not np.isfinite(samples).all():
            raise ValueError("Empty or non-finite waveform")
        items.append({"array": samples.T.mean(axis=0), "sampling_rate": rate})
    return {"audio": items}


def encode_shard(model, metadata, parquet, name_col, expected):
    from datasets import Dataset
    from mteb._create_dataloaders import create_dataloader

    matrices = []
    offset = 0
    for batch in parquet.iter_batches(
        columns=[name_col, "audio"], batch_size=16, use_threads=False
    ):
        n = len(batch)
        names = batch.column(name_col).to_pylist()
        if names != expected[offset : offset + n]:
            raise ValueError(f"Clip order changed at offset {offset}")
        paths = batch.column("audio").field("path").to_pylist()
        for path, name in zip(paths, names, strict=True):
            if path and Path(path).name != name:
                raise ValueError(f"Audio path {path} disagrees with clip {name}")
        table = pa.Table.from_batches([batch]).select(["audio"])
        dataset = Dataset(table.replace_schema_metadata(None)).with_transform(decode)
        loader = create_dataloader(
            dataset, task_metadata=metadata, input_column="audio"
        )
        features = model.encode(
            loader,
            task_metadata=metadata,
            hf_split="train",
            hf_subset="default",
            show_progress_bar=False,
        )
        validate(features, n, model.embed_dim)
        matrices.append(features)
        offset += n
    if offset != len(expected):
        raise ValueError(f"Expected {len(expected)} clips, got {offset}")
    return np.concatenate(matrices)


def validate(features, rows, width):
    if features.shape != (rows, width) or features.dtype != np.float32:
        raise ValueError(f"Unexpected features: {features.shape}, {features.dtype}")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite embedding")


def write_json(path, data):
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def save(path, features, provenance):
    tmp = path.with_suffix(".npy.partial")
    with tmp.open("wb") as stream:
        np.save(stream, features, allow_pickle=False)
    record = {**provenance, "sha256": digest(tmp)}
    tmp.replace(path)
    write_json(path.with_suffix(".json"), record)
    return record


def cached(path, provenance):
    """A partial write, changed input or damaged checkpoint forces re-encoding."""
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        return None
    record = json.loads(sidecar.read_text())
    if record != {**provenance, "sha256": digest(path)}:
        return None
    features = np.load(path, allow_pickle=False)
    validate(features, *provenance["shape"])
    return features


def load_model(encoder):
    import mteb
    import torch

    width, url, expected = MODELS[encoder]
    directory = Path(torch.hub.get_dir()) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / url.rsplit("/", 1)[1]
    if not checkpoint.exists():
        torch.hub.download_url_to_file(url, str(checkpoint), hash_prefix=expected)
    if digest(checkpoint) != expected:
        raise ValueError(f"Unexpected weights at {checkpoint}")
    model = mteb.get_model(f"google/{encoder}", revision="1", device="cpu")
    if model.model.training or model.embed_dim != width or model.sampling_rate != 16000:
        raise ValueError(f"Unexpected model configuration for {encoder}")
    return model


def provenance(task, encoder):
    _, url, weights_hash = MODELS[encoder]
    packages = (
        "torch",
        "torchaudio",
        "torch-vggish-yamnet",
        "numpy",
        "soundfile",
        "mteb",
        "datasets",
        "pyarrow",
    )
    return {
        "dataset": f"mteb/{task}",
        "revision": fetch.REV[task],
        "model": f"google/{encoder}",
        "model_revision": "1",
        "checkpoint_url": url,
        "checkpoint_sha256": weights_hash,
        "mteb_revision": MTEB_REV,
        "decoder": "soundfile float32, channel mean at native rate",
        "device": "cpu",
        "dtype": "float32",
        "versions": {p: version(p) for p in packages}
        | {
            "python": platform.python_version(),
            "libsndfile": sf.__libsndfile_version__,
        },
        "machine": platform.machine(),
        "system": platform.system(),
        "extractor_sha256": digest(Path(__file__)),
    }


def extract(task, encoders, wait_seconds=0):
    import mteb

    start = time.monotonic()
    task_name, name_col, count = TASKS[task]
    metadata = mteb.get_task(task_name).metadata
    if metadata.dataset["revision"] != fetch.REV[task]:
        raise ValueError("Unexpected dataset revision")
    models = {name: load_model(name) for name in encoders}
    records = {name: provenance(task, name) for name in encoders}
    matrices = {name: [] for name in encoders}
    filenames, shards = [], []
    for i, (path, size, sha, _) in enumerate(fetch.files(task)):
        deadline = time.monotonic() + wait_seconds
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(2)
        fetch.check(path, size, sha)
        with pq.ParquetFile(path) as parquet:
            names = (
                parquet.read(columns=[name_col], use_threads=False)
                .column(0)
                .to_pylist()
            )
            shard = {
                "shard": path.name,
                "shard_sha256": sha,
                "row_sha256": row_digest(names),
                "rows": len(names),
            }
            for name, model in models.items():
                key = records[name] | shard | {"shape": [len(names), model.embed_dim]}
                part = FEATURES / "parts" / f"{task}_{name}" / f"{i:02}.npy"
                part.parent.mkdir(parents=True, exist_ok=True)
                features = cached(part, key)
                if features is None:
                    features = encode_shard(model, metadata, parquet, name_col, names)
                    save(part, features, key)
                matrices[name].append(features)
            filenames.extend(names)
            shards.append(shard)
        print(
            f"{task} {len(filenames)}/{count} {time.monotonic() - start:.1f}s",
            flush=True,
        )

    REPORTS.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        prefix = f"{task}_{name}"
        matrix = np.concatenate(matrices[name])
        validate(matrix, count, model.embed_dim)
        record = save(
            FEATURES / f"{prefix}.npy",
            matrix,
            records[name]
            | {
                "row_sha256": row_digest(filenames),
                "shape": list(matrix.shape),
                "shards": shards,
            },
        )
        write_json(REPORTS / f"{prefix}.json", record)
        print(f"{prefix} saved {record['sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Wait up to this long per shard for a concurrent fetch",
    )
    args = parser.parse_args()

    git = ["git", "-C", str(UPSTREAM)]
    if (
        subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        != MTEB_REV
    ):
        raise ValueError("Wrong MTEB checkout")
    subprocess.run(git + ["diff", "--exit-code", "HEAD", "--", "mteb"], check=True)
    os.environ["TORCH_HOME"] = str(FEATURES / "torch")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["MTEB_AUTO_INSTALL_EXTRAS"] = "0"
    import torch

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    import mteb

    if Path(mteb.__file__).resolve().parent != (UPSTREAM / "mteb").resolve():
        raise ValueError("MTEB was not imported from the pinned checkout")
    for task in [args.task] if args.task else TASKS:
        extract(task, [args.model] if args.model else MODELS, args.wait_seconds)


if __name__ == "__main__":
    main()
