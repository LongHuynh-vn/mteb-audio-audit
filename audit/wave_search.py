"""Find long exact, active waveform matches at arbitrary integer frame offsets."""

import hashlib
import io
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import soundfile as sf

# These are detection criteria. Shorter or less variable matches are out of scope.
BLOCK = 256
CHANGES = 32


def minimum_frames(rate):
    """100 ms, rounded up to a whole frame."""
    return (rate + 9) // 10


def decode(raw):
    with sf.SoundFile(io.BytesIO(raw)) as f:
        # Float64 exactly represents normalized integer PCM up through 32 bits.
        if f.subtype not in {
            "PCM_U8",
            "PCM_S8",
            "PCM_16",
            "PCM_24",
            "PCM_32",
            "FLOAT",
            "DOUBLE",
            "MS_ADPCM",
            "IMA_ADPCM",
            "ALAW",
            "ULAW",
        }:
            raise ValueError(f"Unexpected audio subtype {f.subtype}")
        x = f.read(dtype="float64", always_2d=True)
        if len(x) != f.frames or not len(x) or not np.isfinite(x).all():
            raise ValueError("Incomplete or non-finite waveform")
        x[x == 0] = 0  # Canonicalize signed zero for the byte index.
        return x, f.samplerate, f.subtype


def same(a, b):
    """One boolean per frame, true only if all channels agree."""
    result = a[:, 0] == b[:, 0]
    for channel in range(1, a.shape[1]):
        result &= a[:, channel] == b[:, channel]
    return result


def block_changes(x):
    """Count changes between neighboring frame vectors within each block."""
    prefix = np.empty(len(x), dtype=np.int32)
    prefix[0] = 0
    np.cumsum(~same(x[1:], x[:-1]), out=prefix[1:])
    return prefix[BLOCK - 1 :] - prefix[: len(x) - BLOCK + 1]


def minimizers(ranks, width):
    """Leftmost argmin of each sliding window, unique positions in order."""
    n = len(ranks)
    if not 0 < width <= n < 2**32:
        raise ValueError("Invalid sliding window")
    # Position is the secondary key. At a tie, relative order survives a shift.
    keys = ranks.astype(np.uint64) << 32
    keys |= np.arange(n, dtype=np.uint64)
    # The window is a block suffix and a block prefix, possibly the same block.
    cells = np.pad(keys, (0, -n % width), constant_values=np.iinfo(np.uint64).max)
    table = cells.reshape(-1, width)
    prefix = np.minimum.accumulate(table, axis=1).ravel()
    suffix = np.minimum.accumulate(table[:, ::-1], axis=1)[:, ::-1].ravel()
    best = np.minimum(suffix[: n - width + 1], prefix[width - 1 : n])
    return np.concatenate([best[:1], best[1:][best[1:] != best[:-1]]]).astype(np.uint32)


def anchors(x, width, changes=CHANGES):
    """Select one active block inside each width-frame span containing any."""
    if width < BLOCK:
        raise ValueError("Detection window is shorter than one block")
    if len(x) < width:
        return
    # Any deterministic block-local ranking suffices. Mix frame bits to reduce ties.
    u = x.view(np.uint64)
    mixed = u[:, 0].copy()
    for channel in range(1, x.shape[1]):
        mixed = mixed * np.uint64(31) + u[:, channel]
    mixed ^= mixed >> 31
    mixed *= np.uint64(0x9E3779B97F4A7C15)
    mixed ^= mixed >> 29
    prefix = np.empty(len(x) + 1, dtype=np.uint32)
    prefix[0] = 0
    np.cumsum(mixed, dtype=np.uint32, out=prefix[1:])
    ranks = (prefix[BLOCK:] - prefix[:-BLOCK]) >> 1
    inactive = block_changes(x) < changes
    ranks[inactive] = np.iinfo(np.uint32).max
    idx = minimizers(ranks, width - BLOCK + 1)
    for offset in idx[~inactive[idx]].tolist():
        yield (
            hashlib.blake2b(x[offset : offset + BLOCK], digest_size=16).digest(),
            offset,
        )


class Index:
    """Match blocks against previous clips. Digests only nominate pairs and lags."""

    def __init__(self, changes=CHANGES):
        self.buckets = defaultdict(list)
        self.changes = changes

    def add(self, row, x, rate, *, store=True):
        candidates = defaultdict(set)
        for digest, pos in anchors(x, minimum_frames(rate), self.changes):
            key = rate, x.shape[1], digest
            hits = self.buckets.get(key, ())
            for other, offset in hits:
                if other != row:
                    candidates[other].add(offset - pos)
            if store:
                self.buckets[key].append((row, pos))
        return candidates


@dataclass(frozen=True)
class Run:
    start_a: int
    start_b: int
    frames: int
    changed_frames: int
    max_channel_range: float

    @property
    def lag(self):
        return self.start_a - self.start_b


@dataclass(frozen=True)
class Comparison:
    span: int
    equal: int
    longest: int
    runs: tuple[Run, ...]
    hop_cosine: float | None = None


def compare(a, b, lag, minimum, changes=CHANGES):
    """Test a[t + lag] == b[t] exactly. Enumerate maximal active runs."""
    if a.shape[1] != b.shape[1]:
        raise ValueError("Different channel counts")
    i, j = max(lag, 0), max(-lag, 0)
    n = min(len(a) - i, len(b) - j)
    if n <= 0:
        return Comparison(0, 0, 0, ())
    equal = same(a[i : i + n], b[j : j + n])
    edges = np.flatnonzero(np.diff(equal, prepend=False, append=False))
    lengths = edges[1::2] - edges[::2]
    runs = []
    for k in np.flatnonzero(lengths >= minimum):
        start, length = int(edges[2 * k]), int(lengths[k])
        segment = a[i + start : i + start + length]
        if block_changes(segment).max() >= changes:
            runs.append(
                Run(
                    i + start,
                    j + start,
                    length,
                    int(np.count_nonzero(~same(segment[1:], segment[:-1]))),
                    float(np.ptp(segment, axis=0).max()),
                )
            )
    return Comparison(n, int(equal.sum()), int(lengths.max(initial=0)), tuple(runs))
