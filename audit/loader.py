"""Check Datasets' projected row order against PyArrow and the discovery pins."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from audit.fetch import REV, files
from audit.protocol import COLUMNS, load


def audit(task):
    columns = list(COLUMNS[task])
    paths = [str(p) for p, *_ in files(task)]
    data = load_dataset(
        "parquet",
        data_files={"train": paths},
        columns=columns,
        split="train",
        cache_dir=".local/metadata",
        num_proc=1,
    )
    clips = load(task)
    for row in columns:
        if list(data[row]) != [entry[row] for entry in clips.rows]:
            raise ValueError(f"{row} differs in {task}")
    output = Path(f"results/splits/{task}_loader.json")
    output.write_text(
        json.dumps(
            {
                "dataset": task,
                "columns": columns,
                "shards": len(paths),
                "matching_rows": len(data),
                "row_sha256": clips.fingerprint,
            },
            indent=2,
        )
        + "\n"
    )
    print(task, len(data), "metadata rows matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=REV)
    options = parser.parse_args()
    for task in [options.task] if options.task else REV:
        audit(task)
