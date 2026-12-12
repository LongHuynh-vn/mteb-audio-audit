"""Verify pinned, private Parquet inputs. Only the TSV should be distributed."""

import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(".local/data")
REV = {
    "esc50": "31ea534771aaf92c116698355e5cdc2ffda4bb6d",
    "urbansound8K": "5b3867ddd7583a24871acdf6eb5494696ddd4cbc",
}


def files(task):
    with open("shards.tsv") as stream:
        rows = [r for r in csv.reader(stream, delimiter="\t") if r[0] == "mteb/" + task]
    n = 2 if task == "esc50" else 16
    if len(rows) != n:
        raise ValueError(f"Expected {n} shards")
    for i, (name, rev, path, size, digest) in enumerate(rows):
        if rev != REV[task] or not path.startswith(f"data/train-{i:05d}-of-{n:05d}-"):
            raise ValueError(path)
        yield (
            DATA / task / Path(path).name,
            int(size),
            digest,
            f"https://huggingface.co/datasets/{name}/resolve/{rev}/{path}",
        )


def check(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Size mismatch for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Hash mismatch for {path}")


def fetch(row):
    path, size, digest, url = row
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "16384",
                "--speed-time",
                "90",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        check(tmp, size, digest)
        tmp.replace(path)
    else:
        check(path, size, digest)
    print("Verified", path, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        for task in REV:
            list(pool.map(fetch, files(task)))
