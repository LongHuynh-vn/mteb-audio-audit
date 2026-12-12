#!/bin/sh
# Produce a data-free copy from the original verified snapshot.
set -eu
cd "$(dirname "$0")/.."
sh scripts/reproduce.sh verify
nice -n 15 uv run --no-project --python 3.15 python - <<'PY'
import gzip
import hashlib
from pathlib import Path

target = Path("review")
allowed = {".gitignore", ".python-version", "uv.lock", "pyproject.toml", "shards.tsv", "LICENSE", "upstream/LICENSE"}
suffixes = {".py", ".md", ".patch", ".csv", ".json", ".sh"}
items = []
for line in Path("SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    src = Path(name)
    if src.is_absolute() or ".." in src.parts or any(part.startswith(".") for part in src.parts[:-1]):
        raise ValueError(f"Unexpected path {src}")
    if src.resolve() != Path.cwd() / src:
        raise ValueError(f"Unexpected link {src}")
    if src.name.endswith(".csv.gz"):
        with gzip.open(src, "rt", encoding="utf-8") as file:
            for row in file:
                if "\0" in row:
                    raise ValueError(src)
    elif name in allowed or src.suffix in suffixes:
        if "\0" in src.read_text(encoding="utf-8"):
            raise ValueError(src)
    else:
        raise ValueError(f"Unexpected file type {src}")
    items.append((src,expected))

target.mkdir()
for src, expected in items:
    dest = target / src
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"File changed while copying {src}")
    dest.write_bytes(data)
    if src.suffix == ".sh":
        dest.chmod(0o755)
(target / "SHA256SUMS").write_bytes(Path("SHA256SUMS").read_bytes())
print(f"Verified and copied {len(items)} files plus SHA256SUMS")
PY
