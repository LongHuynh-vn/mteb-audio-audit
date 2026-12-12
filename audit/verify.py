"""Audit the distributed manifests and predictions with the Python standard library."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

ROOT = Path("results")
TASKS = {"esc50": (2000, 50, 5), "urbansound8K": (8732, 10, 10)}
SEEDS = (42, *range(10))
ENCODERS = ("yamnet", "vggish")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_text())


def sha(values):
    return hashlib.sha256(struct.pack(f"<{len(values)}q", *values)).hexdigest()


def read_rows(task):
    n, classes, _ = TASKS[task]
    names, labels, sources, folds, raw = [], [], [], [], []
    with (ROOT / f"splits/{task}_rows.csv").open() as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            require(int(row.pop("row")) == i, "Bad row order")
            if task == "esc50":
                keys = "filename", "target", "src_file"
            else:
                keys = "slice_file_name", "classID", "fsID"
                row["start"], row["end"] = float(row["start"]), float(row["end"])
            for k in (*keys[1:], "fold"):
                row[k] = int(row[k])
            names.append(row[keys[0]])
            labels.append(row[keys[1]])
            sources.append(row[keys[2]])
            folds.append(row["fold"])
            raw.append(row)
    report = read(f"splits/{task}.json")
    require(
        len(names) == len(set(names)) == n and len(set(labels)) == classes,
        "Wrong inventory",
    )
    require(
        hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
        == report["metadata_sha256"],
        "Metadata digest mismatch",
    )
    digest = hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
    require(report["row_sha256"] == digest, "Wrong filename digest")
    for enc in ENCODERS:
        metadata = read(f"encoders/{task}_{enc}.json")
        require(
            metadata["row_sha256"] == digest
            and metadata["revision"] == report["revision"],
            "Feature provenance mismatch",
        )
    return labels, sources, folds, raw


def validate_fold(support, test, labels, classes):
    require(set(support).isdisjoint(test), "Support contains held-out row")
    require(
        len(set(support)) == len(support) == classes * 8, "Duplicate or missing support"
    )
    require(len(set(test)) == len(test) > 0, "Bad test indices")
    require(
        min(support + test) >= 0 and max(support + test) < len(labels),
        "Index out of bounds",
    )
    require(
        Counter(labels[i] for i in support) == Counter(dict.fromkeys(set(labels), 8)),
        "Class quotas changed",
    )


def groups(path):
    with gzip.open(ROOT / path, "rt", newline="") as stream:
        yield from groupby(
            csv.DictReader(stream),
            lambda row: (int(row["seed"]), row["protocol"], int(row["fold"])),
        )


def verify_splits(task, data):
    labels, sources, supplied, raw = data
    n, classes, k = TASKS[task]
    expected = {
        (r["seed"], r["protocol"]): r for r in read(f"splits/{task}.json")["runs"]
    }
    protocols = {"stock", "supplied", "group5", "reset5"} | (
        {"reset10"} if k == 10 else set()
    )
    require(
        set(expected) == {(s, p) for s in SEEDS for p in protocols}, "Missing split"
    )
    base = read(f"replay/{task}_base.json")
    patched = read(f"replay/{task}_patched.json")
    require(
        base == [r for r in patched if r["protocol"] == "stock"],
        "Patch changed legacy replay",
    )
    traces = {
        (r["seed"], r["protocol"], f["fold"]): f
        for r in patched
        if "encoder" not in r
        for f in r["trace"]
    }
    tests, pairs42 = {}, set()
    for (s, p), block in groupby(
        groups(f"splits/{task}.csv.gz"), lambda item: item[0][:2]
    ):
        seen = set()
        fold_sources = {}
        row_hits = pairs = matches = overlaps = 0
        count = 0
        for key, rows in block:
            count += 1
            require(key[2] == count, "Unexpected fold order")
            by_role = {"support": [], "test": []}
            for r in rows:
                by_role[r["role"]].append(int(r["row"]))
            a, b = by_role["support"], by_role["test"]
            validate_fold(a, b, labels, classes)
            require(seen.isdisjoint(b), "Repeated test row")
            seen.update(b)
            if p in ("stock", "supplied"):
                trace = traces.pop(key)
                require(
                    trace["support"] == sha(a) and trace["test"] == sha(b),
                    "Evaluator row mismatch",
                )
            if p == "supplied":
                require(all(supplied[i] == count for i in b), "Supplied fold mismatch")
            if p == "group5":
                for j in b:
                    require(
                        fold_sources.setdefault(sources[j], count) == count,
                        "Group split leaked a source",
                    )
            tests[key] = b
            neighbors = defaultdict(list)
            for i in a:
                neighbors[sources[i]].append(i)
            for j in b:
                hits = neighbors.get(sources[j], [])
                if not hits:
                    continue
                row_hits += 1
                pairs += len(hits)
                matches += any(labels[i] == labels[j] for i in hits)
                if k == 10:
                    overlaps += any(
                        min(raw[j]["end"], raw[i]["end"])
                        - max(raw[j]["start"], raw[i]["start"])
                        > 1e-6
                        for i in hits
                    )
                if (s, p) == (42, "stock"):
                    pairs42.update((count, i, j) for i in hits)
        require(
            count == (k if p in ("reset10", "supplied") else 5) and len(seen) == n,
            "Incomplete partition",
        )
        r = expected.pop((s, p))
        require(
            (row_hits, matches, pairs, overlaps if k == 10 else None)
            == (r["source"], r["source_and_label"], r["pairs"], r["nominal_overlap"]),
            "Exposure count mismatch",
        )
    require(not expected and not traces, "Missing folds")
    with (ROOT / f"wave/{task}_stock.csv").open() as stream:
        for row in csv.DictReader(stream):
            pairs42.remove(
                tuple(int(row[key]) for key in ("cv_fold", "a_row", "b_row"))
            )
    require(not pairs42, "Missing waveform comparisons")
    return tests


def verify_scores(task, encoder, labels, tests):
    stem = f"scores/{task}_{encoder}"
    runs = read(stem + ".json")
    ref = {
        (r["seed"], r["protocol"], f["fold"]): f
        for r in runs["runs"]
        for f in r["folds"]
    }
    require(ref.keys() == tests.keys(), "Score partitions differ")
    replay = {
        r["protocol"]: r
        for r in read(f"replay/{task}_patched.json")
        if r.get("encoder") == encoder
    }
    predictions = {p: [-1] * len(labels) for p in ["stock", "supplied"]}
    classes = set(labels)
    for key, rows in groups(stem + ".csv.gz"):
        indices, correct, retry, changed = [], 0, 0, 0
        for r in rows:
            i, j, h = int(r["row"]), int(r["prediction"]), int(r["prediction_500"])
            require(j in classes and h in classes, "Unknown predicted class")
            indices.append(i)
            correct += j == labels[i]
            retry += h == labels[i]
            changed += h != j
            if key[0] == 42 and key[1] in predictions:
                predictions[key[1]][i] = j
        f = ref.pop(key)
        require(
            indices == tests[key]
            and (len(indices), correct, retry, changed)
            == (f["n"], f["correct"], f["correct_500"], f["changed"]),
            "Prediction or fold mismatch",
        )
    require(not ref, "Missing predictions")
    for r in runs["runs"]:
        for suffix in ["", "_500"]:
            values = [f["correct" + suffix] / f["n"] for f in r["folds"]]
            pooled = sum(f["correct" + suffix] for f in r["folds"]) / len(labels)
            require(
                math.isclose(mean(values), r["accuracy" + suffix], abs_tol=1e-14)
                and pooled == r["pooled" + suffix],
                "Accuracy aggregation differs",
            )
        if r["seed"] == 42 and r["protocol"] in predictions:
            p = r["protocol"]
            require(
                sha(predictions[p]) == replay[p]["prediction_sha256"]
                and r["accuracy"] == replay[p]["main_score"],
                "Seed 42 evaluator differs",
            )
    for p, summary in runs["means_0_to_9"].items():
        for metric, value in summary.items():
            rerun = mean(
                r[metric]
                for r in runs["runs"]
                if r["protocol"] == p and r["seed"] != 42
            )
            require(
                math.isclose(value, rerun, abs_tol=1e-14), "Seed aggregation differs"
            )
    print(task, encoder, len(tests), "folds verified")


def verify_files():
    for line in Path("SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = Path(name)
        require(
            not path.is_absolute() and ".." not in path.parts and not path.is_symlink(),
            "Invalid manifest path",
        )
        with path.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                f"Checksum mismatch: {path}",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument(
        "--checksums",
        action="store_true",
        help="Require exact bytes of the archived run",
    )
    args = parser.parse_args()
    if args.checksums:
        verify_files()
    for task in [args.task] if args.task else TASKS:
        data = read_rows(task)
        tests = verify_splits(task, data)
        for encoder in ENCODERS:
            verify_scores(task, encoder, data[0], tests)
