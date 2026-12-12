"""Public Hub metadata and exact byte ranges for non-audio Parquet fields."""

import hashlib
import io
import json
import time
from pathlib import Path

import requests

SESSION = requests.Session()
SESSION.trust_env = False

CACHE = Path(".local/scope")
LIMIT = 2**21


def fetch(url, byte_range=None):
    """Do not accept a fallback to a full file or a different byte range."""
    headers = {"Accept-Encoding": "identity"}
    limit = LIMIT
    if byte_range is not None:
        start, end, size = byte_range
        if not (0 <= start < end <= size and end - start <= LIMIT):
            raise ValueError("Invalid metadata range")
        headers["Range"] = f"bytes={start}-{end - 1}"
        limit = end - start
    for attempt in range(4):
        time.sleep(0.15 if not attempt else 4**attempt)
        try:
            with SESSION.get(url, headers=headers, stream=True, timeout=15) as response:
                response.raise_for_status()
                if byte_range is not None:
                    expected = f"bytes {start}-{end - 1}/{size}"
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range") != expected
                    ):
                        raise ValueError("Unexpected response for a metadata range")
                data = response.raw.read(limit + 1)
                if len(data) > limit or (byte_range is not None and len(data) != limit):
                    raise ValueError("Unexpected response size")
                return data
        except requests.RequestException as error:
            if attempt == 3 or (
                error.response is not None
                and error.response.status_code not in (429, 500, 502, 503, 504)
            ):
                raise


def card(name, repo, revision):
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"{name}.json"
    if not file.exists():
        file.write_bytes(
            fetch(
                f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true"
            )
        )
    data = json.loads(file.read_text())
    if (
        data["id"] != repo
        or data["sha"] != revision
        or data["gated"] is not False
        or data["private"]
    ):
        raise ValueError(
            f"{name} requires a public, ungated dataset at the pinned revision"
        )
    return data


class MetadataFile(io.BytesIO):
    """Serve exact Parquet column chunks. No backing store for waveform bytes."""

    def __init__(self, dataset, shard):
        super().__init__()
        self.size = shard["size"]
        self.url = f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['sha']}/{shard['rfilename']}"
        self.directory = CACHE / hashlib.sha256(self.url.encode()).hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.chunks = []
        self.selected = {}

    def portion(self, start, end):
        cache = self.directory / f"{start}-{end}"
        if not cache.exists():
            cache.write_bytes(fetch(self.url, (start, end, self.size)))
        body = cache.read_bytes()
        if len(body) != end - start:
            raise ValueError("Truncated metadata cache entry")
        self.chunks.append((start, end, hashlib.sha256(body).hexdigest()))
        return body

    def metadata(self):
        import pyarrow.parquet as pq

        tail = self.portion(self.size - 8, self.size)
        length = int.from_bytes(tail[:4], "little")
        if tail[4:] != b"PAR1" or not 0 < length <= LIMIT:
            raise ValueError("Unexpected Parquet footer")
        footer = self.portion(self.size - 8 - length, self.size - 8)
        return pq.read_metadata(io.BytesIO(b"PAR1" + footer + tail))

    def read_columns(self, columns):
        import pyarrow.parquet as pq

        metadata = self.metadata()
        ranges = []
        for i in range(metadata.num_row_groups):
            group = metadata.row_group(i)
            for j in range(group.num_columns):
                chunk = group.column(j)
                if chunk.path_in_schema not in columns:
                    continue
                if chunk.path_in_schema.endswith(".bytes") or chunk.path_in_schema in {
                    "audio",
                    "recording",
                }:
                    raise ValueError("Refusing audio data")
                start = chunk.dictionary_page_offset or chunk.data_page_offset
                end = start + chunk.total_compressed_size
                if ranges and start == ranges[-1][1] and end - ranges[-1][0] <= LIMIT:
                    ranges[-1] = ranges[-1][0], end
                else:
                    ranges.append((start, end))

        for start, end in ranges:
            self.selected[start] = self.portion(start, end)
        parquet = pq.ParquetFile(self, metadata=metadata, pre_buffer=False)
        table = parquet.read(columns=columns, use_threads=False).flatten()
        if (
            set(columns) != set(table.column_names)
            or table.num_rows != metadata.num_rows
        ):
            raise ValueError("Unexpected Parquet schema")
        return table.to_pylist()

    def seek(self, offset, whence=0):
        if whence == io.SEEK_END:
            return super().seek(self.size + offset)
        return super().seek(offset, whence)

    def read(self, size=-1):
        offset = self.tell()
        for start, data in self.selected.items():
            pos = offset - start
            if 0 <= pos and 0 <= size <= len(data) - pos:
                self.seek(offset + size)
                return data[pos : pos + size]
        raise ValueError("Read outside metadata columns")


def projection(dataset, subset, split, columns):
    """Read the specific split named in the release card in shard order."""
    from fnmatch import fnmatchcase

    configs = dataset["cardData"]["configs"]
    config = next(c for c in configs if c["config_name"] == subset)
    pattern = next(d["path"] for d in config["data_files"] if d["split"] == split)
    info = dataset["cardData"]["dataset_info"]
    if isinstance(info, list):
        info = next(x for x in info if x["config_name"] == subset)
    if any(
        field["name"] in {"fold", "fold_id", "foldID", "fold_idx"}
        for field in info["features"]
    ):
        raise ValueError("Check any supplied folds explicitly")
    expected = next(s["num_examples"] for s in info["splits"] if s["name"] == split)
    rows = []
    sources = []
    for shard in sorted(dataset["siblings"], key=lambda s: s["rfilename"]):
        path = shard["rfilename"]
        if fnmatchcase(path, pattern):
            if not path.endswith(".parquet"):
                raise ValueError("Unexpected data format")
            file = MetadataFile(dataset, shard)
            chunk_rows = file.read_columns(columns)
            rows.extend(chunk_rows)
            sources.append(
                {
                    "file": path,
                    "rows": len(chunk_rows),
                    "size": shard["size"],
                    "lfs_sha256": shard["lfs"]["sha256"],
                    "ranges": len(file.chunks),
                    "bytes_read": sum(b - a for a, b, _ in file.chunks),
                    "ranges_sha256": hashlib.sha256(
                        json.dumps(file.chunks, separators=(",", ":")).encode()
                    ).hexdigest(),
                }
            )
    if len(rows) != expected:
        raise ValueError(f"{subset}/{split} length differs from card")
    return rows, sources


def verified_shard(dataset, source, directory):
    """For the separate waveform checks, verify each complete public file."""
    import shutil
    from urllib.request import urlopen

    if dataset["private"] or dataset["gated"] is not False:
        raise ValueError("Expected public ungated data")
    directory.mkdir(parents=True, exist_ok=True)
    name = source["rfilename"]
    path = directory / Path(name).name
    candidate = path
    if not path.exists():
        time.sleep(1)
        candidate = path.with_suffix(".partial")
        url = f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['sha']}/{name}"
        with urlopen(url, timeout=90) as response, candidate.open("wb") as target:
            if response.status != 200:
                raise ValueError("Unexpected response for the complete file")
            shutil.copyfileobj(response, target, 2**20)
    with candidate.open("rb") as f:
        if (
            candidate.stat().st_size != source["size"]
            or hashlib.file_digest(f, "sha256").hexdigest() != source["lfs"]["sha256"]
        ):
            raise ValueError(f"{name} checksum failed")
    if path != candidate:
        candidate.replace(path)
    return path
