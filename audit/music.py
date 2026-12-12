"""Exploratory GTZANGenre extension using the published repeats and PCM groups."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from audit import encode
from audit.matched import evaluate, stock_folds
from audit.matched_run import write_predictions
from audit.matched_stats import summarize
from audit.protocol import ENCODERS, SEEDS
from audit.scope_gtzan import REVISION, shards

OUT = Path("results/music")
SCOPE = Path("results/scope")


def get_rows():
    with (SCOPE / "gtzan_rows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["row"]) for r in rows] != list(range(1000)):
        raise ValueError("Invalid row index")
    return rows


def extract(encoder):
    os.environ["TORCH_HOME"] = str(encode.FEATURES / "torch")
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["MTEB_AUTO_INSTALL_EXTRAS"] = "0"
    import mteb
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if Path(mteb.__file__).resolve().parent != (encode.UPSTREAM / "mteb").resolve():
        raise ValueError("Expected unmodified MTEB")
    task = mteb.get_task("GTZANGenre")
    if task.metadata.dataset["revision"] != REVISION:
        raise ValueError("Unexpected GTZAN revision")
    model = encode.load_model(encoder)
    rows = get_rows()
    all_names, parts, records = [], [], []
    path = encode.FEATURES / "parts" / f"gtzan_{encoder}"
    path.mkdir(parents=True, exist_ok=True)
    for i, file in enumerate(shards()):
        parquet = pq.ParquetFile(file)
        ids = parquet.read(
            columns=["audio.path", "label"], use_threads=False
        ).to_pylist()
        names = [entry["audio"]["path"] for entry in ids]
        for j, entry in enumerate(ids, len(all_names)):
            if entry["audio"]["path"] != rows[j]["filename"] or entry["label"] != int(
                rows[j]["label"]
            ):
                raise ValueError(f"Filename or label mismatch at row {j}")
        all_names.extend(names)
        record = {
            "shard": file.name,
            "shard_sha256": encode.digest(file),
            "row_sha256": encode.row_digest(names),
            "model": encoder,
            "revision": REVISION,
            "checkpoint_sha256": encode.MODELS[encoder][2],
            "extractor_sha256": encode.digest(Path(encode.__file__)),
            "mteb_revision": encode.MTEB_REV,
            "shape": [len(ids), model.embed_dim],
        }
        part = path / f"{i:02}.npy"
        x = encode.cached(part, record)
        if x is None:
            batches = []
            offset = 0
            for batch in parquet.iter_batches(
                columns=["audio"], batch_size=6, use_threads=False
            ):
                data = batch.to_pydict()
                if [item["path"] for item in data["audio"]] != names[
                    offset : offset + len(batch)
                ]:
                    raise ValueError("GTZAN audio order changed")
                batches.append(
                    model.get_audio_embeddings(
                        [encode.decode(data)], show_progress_bar=False
                    )
                )
                offset += len(batch)
            x = np.concatenate(batches)
            encode.validate(x, len(ids), model.embed_dim)
            encode.save(part, x, record)
        parts.append(x)
        records.append(record)
        print(encoder, len(all_names), flush=True)
    x = np.concatenate(parts)
    encode.validate(x, 1000, model.embed_dim)
    provenance = {
        "row_sha256": encode.row_digest(all_names),
        "shards": records,
        "shape": list(x.shape),
    }
    sidecar = encode.save(encode.FEATURES / f"gtzan_{encoder}.npy", x, provenance)
    encode.write_json(OUT / f"{encoder}_features.json", sidecar)


def confirm(labels, features, trial):
    import warnings

    import mteb
    from datasets import Dataset, DatasetDict
    from sklearn.exceptions import ConvergenceWarning

    from audit.replay import Cached

    task = mteb.get_task("GTZANGenre")
    task.dataset = DatasetDict(
        train=Dataset.from_dict({"audio": np.arange(len(labels)), "label": labels})
    )
    task.dataset_transform()
    task.data_loaded = True
    original = task._run_experiment

    def observe(train, valid, x_train, x_test, **kwargs):
        support, test = np.array(train["audio"]), np.array(valid["audio"])
        fold = next(f for f in stock_folds(labels, 42) if f.test[0] == test[0])
        np.testing.assert_array_equal(fold.support, support)
        np.testing.assert_array_equal(fold.test, test)
        metrics, prediction = original(train, valid, x_train, x_test, **kwargs)
        np.testing.assert_array_equal(prediction, trial.predictions[test, 0, 0])
        return metrics, prediction

    task._run_experiment = observe
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        score = task.evaluate(Cached(features, False), split="train", encode_kwargs={})[
            "default"
        ]
    return {
        "main_score": score["main_score"],
        "convergence_warnings": sum(
            issubclass(w.category, ConvergenceWarning) for w in caught
        ),
    }


def analyze(encoder):
    rows = get_rows()
    labels = np.array([int(r["label"]) for r in rows])
    meta = json.loads((OUT / f"{encoder}_features.json").read_text())
    path = encode.FEATURES / f"gtzan_{encoder}.npy"
    if meta["sha256"] != encode.digest(path) or meta["row_sha256"] != encode.row_digest(
        [r["filename"] for r in rows]
    ):
        raise ValueError("GTZAN feature mismatch")
    x = np.load(path, allow_pickle=False)
    reference = json.loads((SCOPE / "gtzan_splits.json").read_text())
    splits = {s: list(stock_folds(labels, s)) for s in SEEDS}
    for seed, folds in splits.items():
        for f, target in zip(folds, reference[str(seed)], strict=True):
            np.testing.assert_array_equal(f.support, target["support"])
            np.testing.assert_array_equal(f.test, target["test"])

    results = {}
    for key in ["sturm_fingerprint_group", "pcm_group"]:
        sources = np.array([int(r[key]) for r in rows])
        groups = len(np.unique(sources))
        if groups == len(labels):
            results[key] = {"groups": groups, "exposed": 0}
            continue

        def batch(budget, sources=sources):
            return [
                evaluate(x, labels, sources, splits[s], s, 2, budget) for s in SEEDS
            ]

        trials = batch(100)
        methods = {"logistic100": trials}
        if any(f["warnings"] for t in trials for f in t.fits.values()):
            methods["logistic500"] = batch(500)
        write_predictions(OUT / f"{encoder}_{key}.csv.gz", methods, labels)
        results[key] = {
            "groups": groups,
            "mteb_seed42": confirm(labels, x, trials[0]),
            "methods": {k: summarize(v, labels, sources) for k, v in methods.items()},
        }
        if key == "pcm_group":
            ledger = json.loads((SCOPE / "gtzan_audio.json").read_text())
            distances = [
                float(np.max(np.abs(x[pair["a"]] - x[pair["b"]])))
                for pair in ledger["confirmed_pairs"]
                if pair["full"]
            ]
            results[key]["whole_clip_identity"] = {
                "pairs": len(distances),
                "identical_embeddings": sum(d == 0 for d in distances),
                "largest_absolute_difference": max(distances),
            }
        print(
            encoder,
            key,
            results[key]["methods"]["logistic100"]["strata"]["all"][
                "placebo_minus_targeted_pp"
            ],
            flush=True,
        )
    encode.write_json(OUT / f"{encoder}.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "analyze"))
    parser.add_argument("encoder", choices=ENCODERS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    (extract if args.step == "extract" else analyze)(args.encoder)
