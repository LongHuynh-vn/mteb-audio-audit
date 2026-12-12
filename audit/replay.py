"""Exercise the actual MTEB evaluator with row IDs and cached embeddings."""

import argparse
import csv
import gzip
import hashlib
import json
import warnings
from pathlib import Path

import mteb
import numpy as np
from datasets import Dataset, DatasetDict
from mteb.models.abs_encoder import AbsEncoder
from sklearn.exceptions import ConvergenceWarning

from audit.fetch import REV
from audit.protocol import COLUMNS, ENCODERS, SEEDS, features, load, supports

NAMES = {"esc50": "ESC50", "urbansound8K": "UrbanSound8k"}
OUT = Path("results/replay")


class Cached(AbsEncoder):
    def __init__(self, x, predefined):
        self.x, self.predefined, self.calls = x, predefined, 0

    def encode(self, inputs, **kwargs):
        self.calls += 1
        if self.predefined and set(inputs.dataset.column_names) != {"audio"}:
            raise ValueError(
                f"Unexpected encoder columns {inputs.dataset.column_names}"
            )
        order = np.array([j for batch in inputs for j in batch["audio"]])
        np.testing.assert_array_equal(order, np.arange(len(self.x)))
        return self.x[order]


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


def replay(clips, protocol, seed, encoder=None):
    predefined = protocol == "supplied"
    name = NAMES[clips.task] + (".v2" if predefined else "")
    task = mteb.get_task(name)
    if task.seed != 42 or not task.is_cross_validation or task.samples_per_label != 8:
        raise ValueError("Unexpected task defaults")
    if (
        task.metadata.dataset["revision"] != REV[clips.task]
        or task.label_column_name != COLUMNS[clips.task][1]
    ):
        raise ValueError("Unexpected dataset identity")
    task = type(task)(seed=seed)
    data = {
        "audio": np.arange(len(clips.label)),
        "fold": clips.fold,
        task.label_column_name: clips.label,
        "source": clips.source,
    }
    task.dataset = DatasetDict(train=Dataset.from_dict(data))
    task.dataset_transform()
    task.data_loaded = True
    expected = list(supports(clips, seed, protocol))
    model = Cached(
        features(clips, encoder) if encoder else np.arange(len(clips.label))[:, None],
        predefined,
    )
    original_run = task._run_experiment
    traces = []
    predictions = np.full(len(clips.label), -1)

    def observe(train, valid, x_train, x_test, **kwargs):
        fold, a, b = expected[len(traces)]
        np.testing.assert_array_equal(list(train["audio"]), a)
        np.testing.assert_array_equal(list(valid["audio"]), b)
        np.testing.assert_array_equal(x_train, model.x[a])
        np.testing.assert_array_equal(x_test, model.x[b])
        traces.append({"fold": fold, "support": digest(a), "test": digest(b)})
        if encoder:
            scores, preds = original_run(train, valid, x_train, x_test, **kwargs)
            predictions[b] = preds
            return scores, preds
        return {"accuracy": 0.0}, []

    task._run_experiment = observe
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", ConvergenceWarning)
        report = task.evaluate(model, split="train", encode_kwargs={}, num_proc=1)[
            "default"
        ]
    if len(traces) != len(expected) or model.calls != 1:
        raise ValueError("Unexpected fold or encoding count")
    result = {"task": name, "seed": seed, "protocol": protocol, "trace": traces}
    if encoder:
        if np.any(predictions < 0):
            raise ValueError("Missing predictions")
        result.update(
            encoder=encoder,
            main_score=report["main_score"],
            accuracy=report["accuracy"],
            prediction_sha256=digest(predictions),
            warnings=sum(issubclass(w.category, ConvergenceWarning) for w in seen),
        )
    return result


def compare(task):
    summary = {}
    base = json.loads((OUT / f"{task}_base.json").read_text())
    changed = json.loads((OUT / f"{task}_patched.json").read_text())
    if base != [r for r in changed if r["protocol"] == "stock"]:
        raise ValueError("Legacy evaluation changed")
    for enc in ENCODERS:
        scores = json.loads(Path(f"results/scores/{task}_{enc}.json").read_text())[
            "runs"
        ]
        pred = {
            p: np.full(sum(f["n"] for f in scores[0]["folds"]), -1)
            for p in ["stock", "supplied"]
        }
        with gzip.open(f"results/scores/{task}_{enc}.csv.gz", "rt") as stream:
            for row in csv.DictReader(stream):
                if row["protocol"] in pred and row["seed"] == "42":
                    pred[row["protocol"]][int(row["row"])] = int(row["prediction"])
        for protocol, values in pred.items():
            ref = next(
                r for r in scores if r["seed"] == 42 and r["protocol"] == protocol
            )
            live = next(
                r
                for r in changed
                if r.get("encoder") == enc and r["protocol"] == protocol
            )
            if (
                live["accuracy"] != live["main_score"]
                or live["accuracy"] != ref["accuracy"]
                or digest(values) != live["prediction_sha256"]
                or live["warnings"] != sum(f["warnings"] for f in ref["folds"])
            ):
                raise ValueError("Score, predictions or warning count differs")
            summary[f"{enc}_{protocol}"] = live["accuracy"]
    print(task, "Validated legacy parity and independent predictions", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("base", "patched", "compare"))
    parser.add_argument("--task", choices=REV)
    parser.add_argument(
        "--ids",
        action="store_true",
        help="Check all archived folds using only row metadata",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for task in [args.task] if args.task else REV:
        if args.version == "compare":
            compare(task)
            continue
        patched = args.version == "patched"
        path = Path(".local") / ("patched" if patched else "upstream")
        if Path(mteb.__file__).resolve().parent != (path / "mteb").resolve():
            raise ValueError("Wrong imported checkout")
        results = []
        if args.ids:
            from audit.protocol import Clips
            from audit.verify import read_rows

            y, src, folds, rows = read_rows(task)
            clips = Clips(
                task,
                [r[COLUMNS[task][0]] for r in rows],
                np.array(y),
                np.array(src),
                np.array(folds),
                rows,
            )
        else:
            clips = load(task)
        warnings.filterwarnings("ignore", message="The task .* is currently in beta.*")
        for protocol in ["stock", "supplied"] if patched else ["stock"]:
            for seed in SEEDS:
                results.append(replay(clips, protocol, seed))
            if args.ids:
                continue
            for encoder in ENCODERS:
                result = replay(clips, protocol, 42, encoder)
                print(
                    task,
                    protocol,
                    encoder,
                    result["accuracy"],
                    result["warnings"],
                    flush=True,
                )
                results.append(result)
        archive = OUT / f"{task}_{args.version}.json"
        if args.ids:
            expected = [
                r for r in json.loads(archive.read_text()) if "encoder" not in r
            ]
            if results != expected:
                raise ValueError(f"{archive} does not match the live evaluator")
            print(
                task,
                args.version,
                sum(len(r["trace"]) for r in results),
                "evaluator folds verified",
            )
        else:
            archive.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
