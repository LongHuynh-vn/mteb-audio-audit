"""Compare the pinned metadata and audio payloads to release checksums."""

import csv
import hashlib
import io
import json
import subprocess
import tarfile
import zlib
from pathlib import Path

import pyarrow as pa

from .wave import ESC, OUT, URBAN, clips, records

ZENODO = "https://zenodo.org/records/"
ARCHIVE = ZENODO + "1203745/files/UrbanSound8K.tar.gz"
INDEX = {
    URBAN: (
        ZENODO + "11176928/files/urbansound8k_index_1.0.json",
        "eb1773e82eb574fb4bf839e6ddae1c40025045bf14598791d2ead16e51350c23",
    ),
    ESC: (
        ZENODO + "11176809/files/esc50_index_2.0.json",
        "13c2dc51adf28481b2a6400e4698bc9d8f9c621f93d783270b204e187285ee76",
    ),
}
CSV_SHA256 = "b207f7a53f9e5eb02a5dd71d58fb8b66c88c24c0637b926dc72d9d400a6a2354"
CACHE = Path(".local/wave")


def fetch(url, expected, *options):
    dest = CACHE / expected
    if not dest.exists():
        payload = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-filesize",
                "2000000",
                *options,
                url,
            ]
        )
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Unexpected download for {url}")
        dest.write_bytes(payload)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Modified cache for {url}")
    return dest.read_bytes()


def release_csv():
    # Also accept an unmodified file extracted from a full archive download.
    path = CACHE / "UrbanSound8K.csv"
    if path.exists():
        raw = path.read_bytes()
    else:
        tail = fetch(
            ARCHIVE,
            "147aca627c050af1cfe33fcbc1d155903f3052a0c05db996b821b60f7bfc2997",
            "--range",
            "-1000000",
        )
        # Specific to this archive's byte-aligned DEFLATE block. Early bytes
        # can refer to an unavailable dictionary. Trust only the pinned CSV.
        inflater = zlib.decompressobj(-15, zdict=bytes(32768))
        end = inflater.decompress(tail[52:])
        i = end.index(b"UrbanSound8K/metadata/UrbanSound8K.csv")
        info = tarfile.TarInfo.frombuf(
            end[i : i + 512], encoding="utf-8", errors="strict"
        )
        raw = end[i + 512 : i + 512 + info.size]
    if hashlib.sha256(raw).hexdigest() != CSV_SHA256:
        raise ValueError("Unexpected UrbanSound8K release metadata")
    return raw


def check_fields(record, original):
    return [k for k, v in original.items() if record[k] != type(record[k])(v)]


def compare_release(task):
    url, digest = INDEX[task]
    index = json.loads(fetch(url, digest))
    expected = index["clips"]
    result = {"soundata_index": url, "index_sha256": digest}
    metadata = {}
    if task == URBAN:
        raw = release_csv()
        checksum = hashlib.md5(raw).hexdigest()
        if checksum != index["metadata"]["UrbanSound8K.csv"][1]:
            raise ValueError("Unexpected release CSV checksum")
        original = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
        metadata = {r["slice_file_name"]: r for r in original}
        if len(metadata) != len(original):
            raise ValueError("Repeated release filename")
        result.update(csv_sha256=CSV_SHA256, csv_md5=checksum, archive=ARCHIVE)
    rows = clips(task)
    filenames = [r.name for r in rows]
    if {s + ".wav" for s in expected} != set(filenames):
        raise ValueError("Unexpected filenames in audio manifest")
    if metadata:
        if metadata.keys() != set(filenames):
            raise ValueError("Unexpected filenames in original metadata")
        result.update(
            same_csv_order=list(metadata) == filenames,
            csv_fields=list(original[0]),
            csv_differences={},
            max_abs_seconds={"start": 0.0, "end": 0.0},
            differences_after_rounding_to_us=[],
        )
    failures = []
    for name, rec in zip(filenames, records(task), strict=True):
        if name != rec.get("slice_file_name", rec.get("filename")):
            raise ValueError(name)
        path, md5 = expected[name[:-4]]["audio"]
        if (
            Path(path).name != name
            or hashlib.md5(rec["audio"]["bytes"]).hexdigest() != md5
        ):
            failures.append(name)
        if metadata:
            for key in check_fields(rec, metadata[name]):
                result["csv_differences"].setdefault(key, []).append(name)
                if key in ("start", "end"):
                    original_time = float(metadata[name][key])
                    result["max_abs_seconds"][key] = max(
                        result["max_abs_seconds"][key], abs(rec[key] - original_time)
                    )
                    if round(rec[key], 6) != round(original_time, 6):
                        result["differences_after_rounding_to_us"].append([name, key])
    result.update(
        rows=len(rows),
        soundata_wav_md5_matches=len(rows) - len(failures),
        wav_md5_failures=failures,
    )
    return result


def main():
    pa.set_memory_pool(pa.system_memory_pool())
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {task: compare_release(task) for task in (ESC, URBAN)}
    (OUT / "provenance.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )
    for task, result in results.items():
        print(task, result["soundata_wav_md5_matches"], "matching WAV checksums")


if __name__ == "__main__":
    main()
