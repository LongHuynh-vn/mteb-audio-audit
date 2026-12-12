"""Rebuild row and support manifests without reading audio columns."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold, KFold, PredefinedSplit

from audit.fetch import REV, files

OUT = Path("results/splits")
SEEDS = (42, *range(10))
ENCODERS = ("yamnet", "vggish")
COLUMNS = {
    "esc50": ("filename", "target", "src_file", "fold"),
    "urbansound8K": ("slice_file_name", "classID", "fsID", "fold", "start", "end"),
}
# JSON fingerprints of the metadata projected in the discovery screen.
ROW_HASH = {
    "esc50": "fc31b0c1b41720205583451caf2f0ae62bca48d870588e5b75c8122425ffa35b",
    "urbansound8K": "b50faf60d15a4d617505abd53e608610ba39607957826d1b379faae6bed469f7",
}
ESC_META = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/meta/esc50.csv"
ESC_SHA = "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"


@dataclass
class Clips:
    task: str
    filenames: list[str]
    label: np.ndarray
    source: np.ndarray
    fold: np.ndarray
    rows: list[dict]

    @property
    def fingerprint(self):
        return hashlib.sha256(("\n".join(self.filenames) + "\n").encode()).hexdigest()

    @property
    def protocols(self):
        return ("stock", "reset5", "group5", "supplied") + (
            ("reset10",) if self.task == "urbansound8K" else ()
        )


def check_esc(rows):
    path = Path(".local/esc50.csv")
    if not path.exists():
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", ESC_META, "-o", str(path)], check=True
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != ESC_SHA:
        raise ValueError("ESC-50 reference metadata failed verification")
    with path.open() as stream:
        reference = {r["filename"]: r for r in csv.DictReader(stream)}
    if len(reference) != len(rows):
        raise ValueError("ESC-50 inventory differs")
    for row in rows:
        other = reference[row["filename"]]
        if any(str(row[k]) != v for k, v in other.items()):
            raise ValueError(f"ESC-50 reference metadata differs for {row['filename']}")


def load(task):
    columns = COLUMNS[task]
    keep = (*columns, "category", "esc10", "take") if task == "esc50" else columns
    rows = []
    for path, *_ in files(task):
        rows.extend(
            pq.ParquetFile(path).read(columns=list(keep), use_threads=False).to_pylist()
        )
    if task == "esc50":
        check_esc(rows)
        rows = [{k: row[k] for k in columns} for row in rows]
    if (
        hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        != ROW_HASH[task]
    ):
        raise ValueError(f"Changed row order or metadata for {task}")
    names = [r[columns[0]] for r in rows]
    if len(set(names)) != len(rows):
        raise ValueError("Filenames must be unique")
    y, src, folds = (np.array([r[k] for r in rows]) for k in columns[1:4])
    if set(folds) != set(range(1, (5 if task == "esc50" else 10) + 1)):
        raise ValueError("Unexpected fold identifiers")
    return Clips(task, names, y, src, folds, rows)


def features(clips, encoder):
    path = Path(".local/features") / f"{clips.task}_{encoder}.npy"
    meta = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as stream:
        if meta["sha256"] != hashlib.file_digest(stream, "sha256").hexdigest():
            raise ValueError(f"Feature file failed verification: {path.name}")
    if meta["row_sha256"] != clips.fingerprint:
        raise ValueError("Feature alignment failed")
    x = np.load(path, allow_pickle=False)
    if (
        x.shape != (len(clips.rows), {"yamnet": 1024, "vggish": 128}[encoder])
        or not np.isfinite(x).all()
    ):
        raise ValueError("Unexpected feature shape or values")
    return x


def supports(clips, seed, protocol):
    if protocol not in clips.protocols:
        raise ValueError(protocol)
    if protocol == "supplied":
        splitter = PredefinedSplit(clips.fold - 1).split()
    elif protocol == "group5":
        splitter = GroupKFold(5).split(clips.label, groups=clips.source)
    else:
        k = 10 if protocol == "reset10" else 5
        splitter = KFold(k, shuffle=True, random_state=seed).split(clips.label)

    permutation = None
    n_classes = len(set(clips.label))
    for fold, (train, test) in enumerate(splitter, 1):
        # The existing CV path reshuffles fold one's permutation in place.
        if protocol != "stock" or permutation is None:
            permutation = np.arange(len(train))
        np.random.RandomState(seed).shuffle(permutation)
        used = Counter()
        support = []
        for i in train[permutation]:
            label = clips.label[i]
            if used[label] < 8:
                support.append(i)
                used[label] += 1
                if len(support) == n_classes * 8:
                    break
        if len(support) != n_classes * 8 or set(support).intersection(test):
            raise ValueError("Invalid support")
        yield fold, np.array(support), test


def exposed(clips, support, test):
    by_source = defaultdict(list)
    for i in support:
        by_source[clips.source[i]].append(i)
    for j in test:
        indices = by_source.get(clips.source[j], [])
        same = [i for i in indices if clips.label[i] == clips.label[j]]
        yield j, indices, same


@contextmanager
def csv_writer(path, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as zipped,
        io.TextIOWrapper(zipped, newline="", encoding="utf-8") as stream,
    ):
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(header)
        yield out


def build(task):
    clips = load(task)
    by_source = defaultdict(set)
    for s, fold in zip(clips.source, clips.fold, strict=True):
        by_source[int(s)].add(int(fold))
    mixed = sorted(s for s, folds in by_source.items() if len(folds) > 1)
    summary = {
        "dataset": f"mteb/{task}",
        "revision": REV[task],
        "rows": len(clips.rows),
        "sources": len(by_source),
        "sources_in_multiple_supplied_folds": mixed,
        "row_sha256": clips.fingerprint,
        "metadata_sha256": ROW_HASH[task],
        "supplied_fold_sizes": np.bincount(clips.fold)[1:].tolist(),
        "runs": [],
    }
    if task == "esc50":
        summary["reference"] = {
            "url": ESC_META,
            "sha256": ESC_SHA,
            "matched_all_columns": len(clips.rows),
        }

    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / f"{task}_rows.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["row", *COLUMNS[task]])
        for i, row in enumerate(clips.rows):
            writer.writerow([i, *(row[k] for k in COLUMNS[task])])
    with csv_writer(
        OUT / f"{task}.csv.gz", ["seed", "protocol", "fold", "role", "row"]
    ) as writer:
        for seed in SEEDS:
            for protocol in clips.protocols:
                tested = np.zeros(len(clips.rows), dtype=int)
                hits, same_label, pairs, times = 0, 0, 0, 0
                for fold, support, test in supports(clips, seed, protocol):
                    tested[test] += 1
                    for role, indices in [("support", support), ("test", test)]:
                        writer.writerows(
                            (seed, protocol, fold, role, i) for i in indices
                        )
                    for j, shared, same in exposed(clips, support, test):
                        hits += int(bool(shared))
                        pairs += len(shared)
                        same_label += int(bool(same))
                        if task == "urbansound8K":
                            b = clips.rows[j]
                            times += int(
                                any(
                                    min(clips.rows[i]["end"], b["end"])
                                    - max(clips.rows[i]["start"], b["start"])
                                    > 1e-6
                                    for i in shared
                                )
                            )
                if not np.all(tested == 1) or (protocol == "group5" and hits):
                    raise ValueError("Invalid partition")
                summary["runs"].append(
                    {
                        "seed": seed,
                        "protocol": protocol,
                        "source": hits,
                        "source_and_label": same_label,
                        "pairs": pairs,
                        "nominal_overlap": times if task == "urbansound8K" else None,
                    }
                )
    (OUT / f"{task}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(task, summary["runs"][: len(clips.protocols)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=REV)
    args = parser.parse_args()
    for task in [args.task] if args.task else REV:
        build(task)
