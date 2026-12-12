"""Verify exact contiguous matches in the two pinned waveform corpora."""

import csv
import io
import json
import wave
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .fetch import REV, check, files
from .wave_search import BLOCK, CHANGES, Index, compare, decode, minimum_frames

OUT = Path("results/wave")
URBAN = "urbansound8K"
ESC = "esc50"


@dataclass(frozen=True)
class Clip:
    name: str
    src: int
    label: int
    fold: int
    start: float | None = None
    end: float | None = None


@dataclass(frozen=True)
class Format:
    rate: int
    channels: int
    frames: int
    subtype: str

    @property
    def key(self):
        return (self.rate, self.channels)

    @property
    def long_enough(self):
        return self.frames >= minimum_frames(self.rate)

    def comparable_bytes(self, other):
        return self.subtype == other.subtype and (
            self.subtype.startswith("PCM_") or self.subtype in ("FLOAT", "DOUBLE")
        )


def clips(task):
    rows = []
    for path, size, digest, _ in files(task):
        check(path, size, digest)
        columns = (
            ["slice_file_name", "fsID", "classID", "fold", "start", "end"]
            if task == URBAN
            else ["filename", "src_file", "target", "fold"]
        )
        table = pq.ParquetFile(path).read(columns=columns, use_threads=False)
        rows.extend(
            Clip(*fields)
            for fields in zip(*[table[c].to_pylist() for c in columns], strict=True)
        )
    if len(rows) != {ESC: 2000, URBAN: 8732}[task] or len(
        {r.name for r in rows}
    ) != len(rows):
        raise ValueError(f"Unexpected row count or repeated filename in {task}")
    return rows


def records(task):
    """Keep Parquet reads single-threaded. One page can still span a row group."""
    for path, *_ in files(task):
        with pq.ParquetFile(path, pre_buffer=False) as f:
            for group in range(f.num_row_groups):
                for batch in f.iter_batches(
                    batch_size=4, row_groups=[group], use_threads=False
                ):
                    yield from batch.to_pylist()


def audio(task, rows):
    for clip, rec in zip(rows, records(task), strict=True):
        path = rec["audio"]["path"]
        if rec.get("filename", rec.get("slice_file_name")) != clip.name or (
            path and Path(path).name != clip.name
        ):
            raise ValueError(f"Wrong audio row for {clip.name}")
        yield rec["audio"]["bytes"]


def stock(rows):
    """Reconstruct seed 42 by composing permutations of *positions*."""
    shuffled = np.random.RandomState(42).permutation(len(rows))
    folds = np.array_split(shuffled, 5)
    step = np.random.RandomState(42).permutation(len(rows) - len(folds[0]))
    order = np.arange(len(step))
    labels = {row.label for row in rows}
    for fold, held in enumerate(folds, 1):
        pool = np.delete(np.arange(len(rows)), held)
        order = order[step]  # Positions from fold one survive into later, larger pools.
        used = Counter()
        support = []
        for i in pool[order].tolist():
            label = rows[i].label
            if used[label] < 8:
                used[label] += 1
                support.append(i)
        if used != Counter(dict.fromkeys(labels, 8)):
            raise ValueError("Incomplete eight-shot support")
        yield fold, support, sorted(held.tolist())


def adjacent(a, b):
    if a.start is None:
        return False
    prefix_a, idx_a = a.name[:-4].rsplit("-", 1)
    prefix_b, idx_b = b.name[:-4].rsplit("-", 1)
    return prefix_a == prefix_b and abs(int(idx_b) - int(idx_a)) == 1


def hop_lag(a, b, rate):
    return (
        2
        * rate
        * (int(b.name[:-4].rsplit("-", 1)[1]) - int(a.name[:-4].rsplit("-", 1)[1]))
    )


def adjusted_lag(a, b, rate):
    """Exploratory offset assuming 2 s instead of 0.5 s per slice index."""
    return round((b.start - a.start) * rate + 0.75 * hop_lag(a, b, rate))


def nominal(a, b):
    return a.start is not None and min(a.end, b.end) - max(a.start, b.start) > 1e-6


def nominate(task, rows, changes=CHANGES):
    index = Index(changes)
    formats = []
    candidates = {}
    for j, raw in enumerate(audio(task, rows)):
        x, rate, subtype = decode(raw)
        formats.append(Format(rate, x.shape[1], len(x), subtype))
        for i, lags in index.add(j, x, rate).items():
            candidates[i, j] = lags
    return formats, candidates


def extra_lags(rows, formats, stock_pairs, siblings):
    """Explicit direct checks run even when the index supplies no candidate."""
    requested = defaultdict(set)
    for i, j in siblings:
        if formats[i].key != formats[j].key:
            continue
        a, b = rows[i], rows[j]
        rate = formats[i].rate
        if adjacent(a, b):
            hop = hop_lag(a, b, rate)
            requested[i, j].update((hop - 1, hop, hop + 1))
        if a.start is not None and (
            adjacent(a, b)
            or (i, j) in stock_pairs
            or (j, i) in stock_pairs
            or a.fold != b.fold
        ):
            delta = round((b.start - a.start) * rate)
            requested[i, j].add(delta)
            requested[i, j].add(adjusted_lag(a, b, rate))
        if a.fold != b.fold:
            requested[i, j].add(0)
    return requested


def pcm_bytes(raw, start, length):
    """Read the exact interval independently from the WAV data chunk."""
    with wave.open(io.BytesIO(raw)) as stream:
        stream.setpos(start)
        payload = stream.readframes(length)
        if len(payload) != length * stream.getnchannels() * stream.getsampwidth():
            raise ValueError("Incomplete WAV interval")
        return payload


def hop_cosine(a, b, lag):
    """Secondary diagnostic over the predicted two-second shared interval."""
    i, j = max(lag, 0), max(-lag, 0)
    span = min(abs(lag), len(a) - i, len(b) - j)
    if span <= 0:
        return None
    x = a[i : i + span]
    y = b[j : j + span]
    norm = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / norm) if norm > 0 else None


def verify(task, rows, formats, candidates, explicit, changes=CHANGES):
    """Second pass retains only earlier clips with a pending comparison."""
    needed = defaultdict(list)
    last = {}
    for i, j in sorted(candidates.keys() | explicit.keys()):
        needed[j].append(i)
        last[i] = j
    saved = {}

    @lru_cache(maxsize=12)
    def previous(i):
        return decode(saved[i])

    tests = {}
    runs = defaultdict(list)
    if not needed:
        return tests, runs
    for j, raw in enumerate(audio(task, rows)):
        if j in last:
            saved[j] = raw
        if j not in needed:
            continue
        b, rate, _ = decode(raw)
        for i in needed[j]:
            a, rate_a, _ = previous(i)
            if (
                rate != rate_a
                or a.shape[1] != b.shape[1]
                or formats[i].key != formats[j].key
            ):
                raise ValueError("Invalid pair alignment")
            lags = candidates.get((i, j), set())
            for lag in sorted(lags | explicit.get((i, j), set())):
                result = compare(a, b, lag, minimum_frames(rate), changes)
                if result.runs:
                    if lag not in lags:
                        raise RuntimeError("Missed qualifying run in direct check")
                    if changes == CHANGES and formats[i].comparable_bytes(formats[j]):
                        for r in result.runs:
                            if pcm_bytes(saved[i], r.start_a, r.frames) != pcm_bytes(
                                raw, r.start_b, r.frames
                            ):
                                raise RuntimeError(
                                    "WAV bytes disagree with decoded samples"
                                )
                    runs[i, j].extend(result.runs)
                if lag in explicit.get((i, j), set()):
                    if (
                        result.longest != 2 * rate
                        and adjacent(rows[i], rows[j])
                        and lag == hop_lag(rows[i], rows[j], rate)
                    ):
                        result = replace(result, hop_cosine=hop_cosine(a, b, lag))
                    tests[i, j, lag] = result
            if last[i] == j:
                del saved[i]
    if saved or len(tests) != sum(map(len, explicit.values())):
        raise RuntimeError("Incomplete verification")
    previous.cache_clear()
    return tests, runs


def pair_data(i, j, rows, formats, tests, runs):
    """Orient every lag from first-listed clip a to second-listed clip b."""
    a, b = rows[i], rows[j]
    h, k = formats[i], formats[j]
    left, right = sorted((i, j))
    sign = 1 if i < j else -1
    same_grid = h.key == k.key
    found = runs.get((left, right), [])
    output = {
        "a_row": i,
        "b_row": j,
        "a": a.name,
        "b": b.name,
        "a_src": a.src,
        "b_src": b.src,
        "a_label": a.label,
        "b_label": b.label,
        "a_fold": a.fold,
        "b_fold": b.fold,
        "a_rate": h.rate,
        "b_rate": k.rate,
        "a_channels": h.channels,
        "b_channels": k.channels,
        "a_subtype": h.subtype,
        "b_subtype": k.subtype,
        "a_frames": h.frames,
        "b_frames": k.frames,
        "same_grid": same_grid,
        "adjacent": adjacent(a, b),
        "timestamp_overlap": nominal(a, b) if a.start is not None else None,
        "active_runs": len(found),
        "best_frames": max((r.frames for r in found), default=0),
        "active_lags": " ".join(str(s) for s in sorted({sign * r.lag for r in found})),
    }
    if same_grid and a.start is not None and a.src == b.src:
        delta = round((b.start - a.start) * h.rate)
        t = tests.get((left, right, sign * delta))
        if t:
            output.update(
                timestamp_lag=delta,
                timestamp_span=t.span,
                timestamp_equal=t.equal,
                timestamp_longest=t.longest,
                timestamp_near_50ms=any(
                    20 * abs(r.lag - sign * delta) <= h.rate for r in found
                ),
            )
            adjusted = adjusted_lag(a, b, h.rate)
            output.update(
                adjusted_lag=adjusted,
                adjusted_longest=tests[left, right, sign * adjusted].longest,
            )
        if adjacent(a, b):
            hop = hop_lag(a, b, h.rate)
            t = tests[left, right, sign * hop]
            output.update(
                hop_lag=hop,
                hop_span=t.span,
                hop_equal=t.equal,
                hop_longest=t.longest,
                hop_active=bool(t.runs),
                exception_cosine=t.hop_cosine,
                shifted_max_longest=max(
                    tests[left, right, sign * (hop + u)].longest for u in (-1, 1)
                ),
            )
    return output


def write_table(path, rows, fields=()):
    headers = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def counts(pairs):
    def tally(items):
        return {
            "pairs": len(items),
            "test_rows": len({p["b_row"] for p in items}),
            "test_sources": len({p["b_src"] for p in items}),
        }

    return {
        "all": tally(pairs),
        "active": tally([p for p in pairs if p["active_runs"]]),
        "at_least_one_second": tally(
            [p for p in pairs if p["best_frames"] >= p["a_rate"]]
        ),
        "at_least_two_seconds": tally(
            [p for p in pairs if p["best_frames"] >= 2 * p["a_rate"]]
        ),
        "near_timestamp": tally([p for p in pairs if p.get("timestamp_near_50ms")]),
    }


def audit(task):
    rows = clips(task)
    by_source = defaultdict(list)
    for i, row in enumerate(rows):
        by_source[row.src].append(i)
    siblings = sorted(p for group in by_source.values() for p in combinations(group, 2))
    folds = list(stock(rows))
    directed = {
        (i, j): f
        for f, support, held in folds
        for i in support
        for j in held
        if rows[i].src == rows[j].src
    }
    formats, candidates = nominate(task, rows)
    explicit = extra_lags(rows, formats, directed, siblings)
    tests, runs = verify(task, rows, formats, candidates, explicit)

    def pair(i, j):
        return pair_data(i, j, rows, formats, tests, runs)

    stock_same = [dict(cv_fold=f, **pair(i, j)) for (i, j), f in directed.items()]
    write_table(OUT / f"{task}_stock.csv", stock_same)
    residual = [pair(i, j) for i, j in siblings if rows[i].fold != rows[j].fold]
    write_table(OUT / f"{task}_supplied_crossings.csv", residual)
    windows = []
    for (i, j), found in sorted(runs.items()):
        for r in found:
            windows.append(
                {
                    "a_row": i,
                    "b_row": j,
                    "a": rows[i].name,
                    "b": rows[j].name,
                    "same_source": rows[i].src == rows[j].src,
                    "same_label": rows[i].label == rows[j].label,
                    "same_fold": rows[i].fold == rows[j].fold,
                    "adjacent": adjacent(rows[i], rows[j]),
                    "rate": formats[i].rate,
                    "channels": formats[i].channels,
                    "start_a": r.start_a,
                    "start_b": r.start_b,
                    "frames": r.frames,
                    "lag": r.lag,
                    "adjusted_error_frames": (
                        r.lag - adjusted_lag(rows[i], rows[j], formats[i].rate)
                        if task == URBAN and rows[i].src == rows[j].src
                        else None
                    ),
                    "changed_frames": r.changed_frames,
                    "max_channel_range": r.max_channel_range,
                }
            )
    write_table(
        OUT / f"{task}_runs.csv",
        windows,
        fields=(
            "a_row",
            "b_row",
            "a",
            "b",
            "same_source",
            "same_label",
            "same_fold",
            "adjacent",
            "rate",
            "channels",
            "start_a",
            "start_b",
            "frames",
            "lag",
            "adjusted_error_frames",
            "changed_frames",
            "max_channel_range",
        ),
    )
    control = Counter()
    for _, support, held in folds:
        for i in support:
            for j in held:
                if rows[i].src == rows[j].src:
                    continue
                control["all"] += 1
                if (
                    formats[i].key == formats[j].key
                    and formats[i].long_enough
                    and formats[j].long_enough
                ):
                    control["eligible"] += 1
                    hit = (min(i, j), max(i, j)) in runs
                    control["active"] += hit
                    if rows[i].label == rows[j].label:
                        control["eligible_same_label"] += 1
                        control["active_same_label"] += hit
    lengths = Counter(h.key for h in formats if h.long_enough)
    summary = {
        "revision": REV[task],
        "clips": len(rows),
        "seed": 42,
        "all_pairs": comb(len(rows), 2),
        "rate_counts": Counter(h.rate for h in formats),
        "channel_counts": Counter(h.channels for h in formats),
        "subtypes": Counter(h.subtype for h in formats),
        "shorter_than_100ms": sum(not h.long_enough for h in formats),
        "eligible_pairs": sum(comb(c, 2) for c in lengths.values()),
        "eligible_same_source_pairs": sum(
            formats[i].key == formats[j].key
            and formats[i].long_enough
            and formats[j].long_enough
            for i, j in siblings
        ),
        "same_source_cross_fold_sources": len({p["a_src"] for p in residual}),
        "active_cross_fold_sources": len(
            {p["a_src"] for p in residual if p["active_runs"]}
        ),
        "same_source_pairs": len(siblings),
        "same_source_cross_fold_pairs": len(residual),
        "candidate_pairs": len(candidates),
        "candidate_lags": sum(map(len, candidates.values())),
        "active_pairs": len(runs),
        "active_runs": len(windows),
        "runs_verified_in_wav_bytes": sum(
            formats[p["a_row"]].comparable_bytes(formats[p["b_row"]]) for p in windows
        ),
        "active_cross_fold_pairs": sum(rows[i].fold != rows[j].fold for i, j in runs),
        "active_different_source_pairs": sum(
            rows[i].src != rows[j].src for i, j in runs
        ),
        "active_different_label_pairs": sum(
            rows[i].label != rows[j].label for i, j in runs
        ),
        "fully_contained_runs": sum(
            p["frames"] == min(formats[p["a_row"]].frames, formats[p["b_row"]].frames)
            for p in windows
        ),
        "stock_same_source_eligible": sum(
            p["same_grid"]
            and formats[p["a_row"]].long_enough
            and formats[p["b_row"]].long_enough
            for p in stock_same
        ),
        "stock_same_source": counts(stock_same),
        "stock_other_source_controls": control,
        "stock_same_source_and_label": counts(
            [p for p in stock_same if p["a_label"] == p["b_label"]]
        ),
    }
    if task == URBAN:
        adj = [pair(i, j) for i, j in siblings if adjacent(rows[i], rows[j])]
        misses = [p for p in adj if p.get("hop_longest") != 2 * p["a_rate"]]
        if misses:
            write_table(OUT / "urbansound8K_adjacent_exceptions.csv", misses)
        summary.update(
            stock_adjacent=counts([p for p in stock_same if p["adjacent"]]),
            stock_timestamp=counts([p for p in stock_same if p["timestamp_overlap"]]),
            stock_no_timestamp_overlap=counts(
                [p for p in stock_same if not p["timestamp_overlap"]]
            ),
            stock_nonadjacent=counts([p for p in stock_same if not p["adjacent"]]),
            adjacent_pairs=len(adj),
            adjacent_exceptions=len(misses),
            adjacent_active=sum(p["active_runs"] > 0 for p in adj),
            adjusted_exact_runs=sum(p["adjusted_error_frames"] == 0 for p in windows),
            adjusted_within_one_frame_runs=sum(
                abs(p["adjusted_error_frames"]) <= 1
                for p in windows
                if p["same_source"]
            ),
            adjacent_timestamp_near=sum(
                p.get("timestamp_near_50ms", False) for p in adj
            ),
            adjacent_shifted_longest_frames=max(
                p.get("shifted_max_longest", 0) for p in adj
            ),
            adjacent_start_delta_seconds=Counter(
                round(abs(rows[i].start - rows[j].start), 6)
                for i, j in siblings
                if adjacent(rows[i], rows[j])
            ),
        )
    return summary


def main():
    pa.set_memory_pool(pa.system_memory_pool())
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"minimum_ms": 100, "block_frames": BLOCK, "minimum_changes": CHANGES}
    for task in (ESC, URBAN):
        summary[task] = audit(task)
        print(task, summary[task]["stock_same_source"], flush=True)
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
