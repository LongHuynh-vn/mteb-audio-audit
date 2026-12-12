"""Intersect exact waveform pairs with each protocol's actual support rows."""

import argparse
import csv
import gzip
import json
from itertools import groupby
from pathlib import Path

from .wave import ESC, OUT, URBAN, Clip, stock, write_table
from .wave_search import CHANGES, minimum_frames


def intersection(rows, links, folds):
    pairs = []
    seen = set()
    for support, test in folds:
        if set(support).intersection(test) or seen.intersection(test):
            raise ValueError("Invalid split")
        seen.update(test)
        held = set(test)
        for i in support:
            pairs.extend((i, j) for j in links[i] & held)
    if seen != set(range(len(rows))):
        raise ValueError("Incomplete test coverage")
    return {
        "pairs": len(pairs),
        "test_rows": len({j for i, j in pairs}),
        "same_label_test_rows": len(
            {j for i, j in pairs if rows[i].label == rows[j].label}
        ),
        "test_sources": len({rows[j].src for i, j in pairs}),
        "same_source_test_rows": len(
            {j for i, j in pairs if rows[i].src == rows[j].src}
        ),
    }


def summarize(task):
    root = Path("results/splits")
    rows = []
    with (root / f"{task}_rows.csv").open() as stream:
        for r in csv.DictReader(stream):
            if int(r["row"]) != len(rows):
                raise ValueError("Nonsequential row order")
            rows.append(
                Clip(
                    r["filename" if task == ESC else "slice_file_name"],
                    int(r["src_file" if task == ESC else "fsID"]),
                    int(r["target" if task == ESC else "classID"]),
                    int(r["fold"]),
                )
            )
    reference = [(support, test) for _, support, test in stock(rows)]
    links = [set() for _ in rows]
    with (OUT / f"{task}_runs.csv").open() as stream:
        for run in csv.DictReader(stream):
            i, j = int(run["a_row"]), int(run["b_row"])
            if (rows[i].name, rows[j].name) != (run["a"], run["b"]):
                raise ValueError("Misaligned waveform rows")
            if (
                i >= j
                or int(run["frames"]) < minimum_frames(int(run["rate"]))
                or int(run["changed_frames"]) < CHANGES
                or int(run["start_a"]) - int(run["start_b"]) != int(run["lag"])
                or str(rows[i].src == rows[j].src) != run["same_source"]
                or str(rows[i].label == rows[j].label) != run["same_label"]
                or str(rows[i].fold == rows[j].fold) != run["same_fold"]
            ):
                raise ValueError("Inconsistent waveform run")
            links[i].add(j)
            links[j].add(i)
    expected = json.loads((root / f"{task}.json").read_text())["runs"]
    output = []
    with gzip.open(root / f"{task}.csv.gz", "rt") as stream:

        def key(r):
            return int(r["seed"]), r["protocol"]

        for (seed, protocol), run in groupby(csv.DictReader(stream), key):
            folds = []
            for _, group in groupby(run, lambda r: r["fold"]):
                members = {"support": [], "test": []}
                for r in group:
                    members[r["role"]].append(int(r["row"]))
                folds.append((members["support"], members["test"]))
            if (seed, protocol) == (42, "stock") and folds != reference:
                raise ValueError("Independent stock split disagrees with manifest")
            output.append(
                dict(
                    dataset=task,
                    seed=seed,
                    protocol=protocol,
                    **intersection(rows, links, folds),
                )
            )
    if [(r["seed"], r["protocol"]) for r in output] != [
        (r["seed"], r["protocol"]) for r in expected
    ]:
        raise ValueError("Wrong set of protocol runs")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify existing counts offline"
    )
    args = parser.parse_args()
    path = OUT / "protocols.csv"
    records = summarize(ESC) + summarize(URBAN)
    if args.check:
        with path.open() as stream:
            if list(csv.DictReader(stream)) != [
                {k: str(v) for k, v in row.items()} for row in records
            ]:
                raise ValueError("Wrong per-protocol exact exposure counts")
        print("Verified", len(records), "waveform exposure summaries")
    else:
        write_table(path, records)
