"""Optional local GTZAN checks. Keep every waveform under the ignored cache."""

from pathlib import Path

from audit.scope_hub import CACHE, card, verified_shard

REPO = "mteb/gtzan-genre"
REVISION = "53efa094d18619a4e2bf36123192ec7a01a7d1bf"
DIRECTORY = CACHE / "gtzan"


def shards():
    dataset = card("GTZANGenre", REPO, REVISION)
    sources = sorted(
        (s for s in dataset["siblings"] if s["rfilename"].endswith(".parquet")),
        key=lambda s: s["rfilename"],
    )
    if len(sources) != 3 or sum(s["size"] for s in sources) != 1_306_815_603:
        raise ValueError("Unexpected GTZAN files")
    for source in sources:
        yield verified_shard(dataset, source, DIRECTORY)


# B. L. Sturm, arXiv:1306.1461, Table 2, columns "Exact" and "Recording".
# Values are row IDs after verifying the complete alphabetical filename order.
# "Exact" here denotes published fingerprint matches, not a PCM comparison.
FINGERPRINT = [
    (350, 351, 370),
    (355, 360, 389),
    (371, 374),
    (398, 399),
    (439, 445),
    (476, 478),
    (533, 551),
    (534, 553),
    (535, 555),
    (536, 558),
    (537, 560),
    (538, 562),
    (539, 565),
    (540, 567),
    (542, 568),
    (543, 569),
    (544, 570),
    (545, 571),
    (546, 572),
    (604, 613),
    (634, 694),
    (640, 661),
    (641, 662),
    (642, 663),
    (643, 664),
    (644, 665),
    (645, 666),
    (658, 916),
    (715, 722),
    (730, 731),
    (745, 746),
    (747, 780),
    (752, 757),
    (754, 760),
    (756, 759),
    (767, 771),
    (787, 790),
    (803, 854),
    (805, 856),
    (808, 857),
    (810, 860),
    (813, 858),
    (841, 869),
    (873, 874),
    (880, 881, 882),
    (875, 891, 892),
]
RECORDING = [
    (142, 153),
    (151, 180),
    (208, 251),
    (252, 260),
    (338, 378),
    (401, 442),
    (446, 465),
    (447, 467),
    (448, 468),
    (449, 469),
    (450, 472),
    (768, 773),
    (715, 721, 722),
    (747, 748, 751),
    (752, 754),
    (757, 760),
    (807, 859),
    (833, 844),
    (885, 896),
]

ARTIST_SOURCE = "https://raw.githubusercontent.com/boblsturm/GTZAN/fedc781026cf1a20034830f8071c98d93a422016/index.txt"
ARTIST_SHA256 = "52b42c6a5a309caae4a4ac1b5ca24ac9959508033735a0237e57b198ec77987e"
GENRES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]
OUT = Path("results/scope")
GT_GROUPS = [
    "artist_group",
    "title_group",
    "sturm_fingerprint_group",
    "sturm_recording_group",
]


def components(clusters):
    """Use the lowest related row as ID. Unlinked rows stay singleton."""
    groups = list(range(1000))
    for cluster in clusters:
        union = {groups[i] for i in cluster}
        groups = [min(union) if old in union else old for old in groups]
    return groups


def attach_groups(rows):
    from hashlib import sha256

    from audit.scope_hub import fetch

    cache = CACHE / "index.txt"
    if not cache.exists():
        cache.write_bytes(fetch(ARTIST_SOURCE))
    if sha256(cache.read_bytes()).hexdigest() != ARTIST_SHA256:
        raise ValueError("GTZAN index digest mismatch")
    lookup = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if ":::" in line:
            filename, artist, title = map(str.strip, line.split(":::"))
            if filename in lookup:
                raise ValueError("Duplicate GTZAN filename")
            lookup[filename] = (artist, title)

    expected = [f"{g}.{i:05d}.wav" for g in GENRES for i in range(100)]
    if [r["audio.path"] for r in rows] != expected or set(lookup) != set(expected):
        raise ValueError("GTZAN ordering or external inventory changed")
    fp = components(FINGERPRINT)
    rec = components(FINGERPRINT + RECORDING)
    artists, titles = {}, {}
    for i, row in enumerate(rows):
        if row["label"] != i // 100:
            raise ValueError("GTZAN filename and genre ID disagree")
        name = row["audio.path"]
        artist, title = lookup[name]
        row.update(
            row=i,
            filename=name,
            artist_group=artists.setdefault(artist, i) if artist else None,
            title_group=titles.setdefault((artist, title), i)
            if artist and title
            else None,
            sturm_fingerprint_group=fp[i],
            sturm_recording_group=rec[i],
        )
    return rows


def write_rows(rows):
    import csv

    pcm = OUT / "gtzan_pcm.csv"
    fields = ["row", "filename", "label", *GT_GROUPS]
    if pcm.exists():
        fields.append("pcm_group")
        with pcm.open() as stream:
            for row, detail in zip(rows, csv.DictReader(stream), strict=True):
                if row["row"] != int(detail["row"]):
                    raise ValueError("PCM and metadata row IDs disagree")
                row["pcm_group"] = int(detail["full_group"])
    with (OUT / "gtzan_rows.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(rows, runs):
    import json

    OUT.mkdir(parents=True, exist_ok=True)
    write_rows(attach_groups(rows))
    (OUT / "gtzan_splits.json").write_text(
        json.dumps(runs, separators=(",", ":")) + "\n"
    )


def checked_decode(raw):
    """Check all float64 samples against the integer frames in the RIFF stream."""
    import io
    import wave
    from hashlib import sha256

    import numpy as np

    from audit.wave_search import decode

    signal, rate, subtype = decode(raw)
    with wave.open(io.BytesIO(raw)) as wav:
        if (rate, subtype) != (22050, "PCM_16") or (
            wav.getframerate(),
            wav.getsampwidth(),
            wav.getnchannels(),
        ) != (rate, 2, 1):
            raise ValueError("Unexpected GTZAN waveform format")
        frames = wav.readframes(wav.getnframes())
        if len(frames) != 2 * wav.getnframes() or not np.array_equal(
            np.frombuffer(frames, dtype="<i2")[:, None], signal * 32768
        ):
            raise ValueError("Integer and floating point waveform decoders disagree")
    return signal, rate, subtype, sha256(frames).hexdigest()


def waveforms(paths, rows, wanted=None):
    """Stream decoded waveforms in Parquet order. Check identity on each pass."""
    from pyarrow.parquet import ParquetFile

    i = 0
    for path in paths:
        for batch in ParquetFile(path).iter_batches(batch_size=4, use_threads=False):
            for row in batch.to_pylist():
                audio = row["audio"]
                if (
                    audio["path"] != rows[i]["filename"]
                    or row["label"] != rows[i]["label"]
                ):
                    raise ValueError(f"GTZAN row {i} does not match the metadata")
                if wanted is None or i in wanted:
                    yield i, checked_decode(audio["bytes"])
                i += 1
    if i != len(rows):
        raise ValueError("Missing GTZAN rows")


def exact_matches(paths, rows):
    """Search all tracks for sample-identical runs at arbitrary integer lags."""
    from dataclasses import asdict
    from hashlib import sha256
    from tempfile import TemporaryDirectory

    import numpy as np

    from audit.wave_search import Index, compare, minimum_frames

    index = Index()
    hashes = {}
    raw_groups = {}
    candidates = {}
    details = []
    for i, (signal, rate, subtype, raw_sha) in waveforms(paths, rows):
        digest = sha256(signal.astype("<f8", copy=False)).hexdigest()
        key = (rate, signal.shape, digest)
        same = hashes.setdefault(key, [])
        full_group = same[0] if same else i
        if full_group != raw_groups.setdefault((rate, signal.shape, raw_sha), i):
            raise ValueError("Integer and float waveform duplicate sets disagree")
        details.append(
            {
                "row": i,
                "rate": rate,
                "frames": len(signal),
                "channels": signal.shape[1],
                "subtype": subtype,
                "sha256_f64le": digest,
                "sha256_s16le": raw_sha,
                "full_group": full_group,
            }
        )
        for j, lags in index.add(i, signal, rate).items():
            candidates[j, i] = lags
        for j in same:
            candidates.setdefault((j, i), set()).add(0)
        same.append(i)

    del index
    wanted = {k for pair in candidates for k in pair}
    matches = []
    with TemporaryDirectory(dir=DIRECTORY) as folder:
        for i, (signal, _, _, raw_sha) in waveforms(paths, rows, wanted):
            if raw_sha != details[i]["sha256_s16le"]:
                raise ValueError("Second decode differs")
            np.save(Path(folder) / f"{i}.npy", signal, allow_pickle=False)

        for (i, j), lags in sorted(candidates.items()):
            a, b = (np.load(Path(folder) / f"{k}.npy", mmap_mode="r") for k in (i, j))
            complete = bool(np.array_equal(a, b))
            if complete != (details[i]["full_group"] == details[j]["full_group"]):
                raise ValueError("Full-track hash and sample equality disagree")
            runs = []
            for lag in sorted(lags):
                result = compare(a, b, lag, minimum_frames(details[i]["rate"]))
                runs.extend(map(asdict, result.runs))
            if complete or runs:
                matches.append({"a": i, "b": j, "full": complete, "runs": runs})
    return details, matches, len(candidates)


def matched_checks(rows, folds, matches):
    """Pair every target with one same-genre support from a different artist."""
    by_pair = {(m["a"], m["b"]): m for m in matches}

    def check(i, j):
        entry = by_pair.get(tuple(sorted((i, j))), {})
        return {
            "support": j,
            "full": entry.get("full", False),
            "longest_active_frames": max(
                (run["frames"] for run in entry.get("runs", [])), default=0
            ),
        }

    def shared(i, j, key):
        return rows[i][key] is not None and rows[i][key] == rows[j][key]

    controls = []
    for fold in folds:
        for i in fold["test"]:
            for j in fold["support"]:
                if not (
                    shared(i, j, "title_group") or shared(i, j, "sturm_recording_group")
                ):
                    continue
                other = next(
                    k
                    for k in fold["support"]
                    if rows[k]["label"] == rows[i]["label"]
                    and rows[k]["artist_group"] is not None
                    and not shared(i, k, "artist_group")
                    and not shared(i, k, "sturm_recording_group")
                )
                controls.append(
                    {
                        "fold": fold["fold"],
                        "test": i,
                        "reported_fingerprint": shared(i, j, "sturm_fingerprint_group"),
                        "candidate": check(i, j),
                        "control": check(i, other),
                    }
                )
    return controls


def audio_report(rows, runs):
    import json

    from audit.wave_search import BLOCK, CHANGES

    details, matches, n_candidates = exact_matches(list(shards()), rows)
    tests = matched_checks(rows, runs[42], matches)
    pairs = {tuple(sorted((m["a"], m["b"]))): m for m in matches}
    checks = {}
    for seed, folds in runs.items():
        events = []
        for fold in folds:
            for i in fold["test"]:
                for j in fold["support"]:
                    match = pairs.get(tuple(sorted((i, j))))
                    if match:
                        events.append(
                            {
                                "fold": fold["fold"],
                                "test": i,
                                "support": j,
                                "full": match["full"],
                            }
                        )
        checks[seed] = {
            "test_rows": len({e["test"] for e in events}),
            "full_test_rows": len({e["test"] for e in events if e["full"]}),
            "pairs": events,
        }
    result = {
        "dataset": REPO,
        "revision": REVISION,
        "tracks": len(details),
        "pairs": len(details) * (len(details) - 1) // 2,
        "block": BLOCK,
        "changes": CHANGES,
        "candidate_pairs": n_candidates,
        "confirmed_pairs": matches,
        "seed42_checks": tests,
        "selected": checks,
    }
    (OUT / "gtzan_audio.json").write_text(json.dumps(result, indent=2) + "\n")
    import csv

    with (OUT / "gtzan_pcm.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(details[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(details)


def run_audio():
    import csv
    import json

    import numpy as np
    import pyarrow as pa

    from audit.protocol import SEEDS, Clips, supports

    pa.set_memory_pool(pa.system_memory_pool())
    with (OUT / "gtzan_rows.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for i, row in enumerate(rows):
        if int(row["row"]) != i:
            raise ValueError("Unexpected row ordering")
        for key in ["row", "label", *GT_GROUPS]:
            row[key] = None if row[key] == "" else int(row[key])
    runs = {
        int(k): v
        for k, v in json.loads((OUT / "gtzan_splits.json").read_text()).items()
    }
    clips = Clips(
        "gtzan",
        [r["filename"] for r in rows],
        np.array([r["label"] for r in rows]),
        np.arange(len(rows)),
        np.zeros(len(rows)),
        rows,
    )
    if set(runs) != set(SEEDS):
        raise ValueError("Unexpected split seeds")
    for seed, folds in runs.items():
        expected = [
            {"fold": i, "support": tr.tolist(), "test": te.tolist()}
            for i, tr, te in supports(clips, seed, "stock")
        ]
        if folds != expected:
            raise ValueError("Independent split replay disagrees")
    audio_report(rows, runs)
    write_rows(rows)


if __name__ == "__main__":
    run_audio()
