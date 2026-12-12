"""Secondary scans for sparse nonconstant matches and cross-corpus overlap."""

import argparse
import json
from collections import Counter

import pyarrow as pa

from .wave import ESC, OUT, URBAN, audio, clips, nominate, stock, verify
from .wave_search import CHANGES, Index, compare, decode, minimum_frames


def sparse(task):
    rows = clips(task)
    formats, candidates = nominate(task, rows, changes=1)
    _, pairs = verify(task, rows, formats, candidates, {}, changes=1)
    exposed = [
        (i, j)
        for _, support, held in stock(rows)
        for i in support
        for j in held
        if (min(i, j), max(i, j)) in pairs
    ]
    same = [(i, j) for i, j in exposed if rows[i].src == rows[j].src]

    def tally(items):
        return {
            "pairs": len(items),
            "test_rows": len({j for i, j in items}),
            "test_sources": len({rows[j].src for i, j in items}),
        }

    runs = [r for matches in pairs.values() for r in matches]
    return {
        "minimum_changes": 1,
        "candidate_pairs": len(candidates),
        "nonconstant_pairs": len(pairs),
        "nonconstant_runs": len(runs),
        "same_source_pairs": sum(rows[i].src == rows[j].src for i, j in pairs),
        "stock_all": tally(exposed),
        "stock_same_source": tally(same),
        "stock_same_source_and_label": tally(
            [(i, j) for i, j in same if rows[i].label == rows[j].label]
        ),
        "max_changes": max((r.changed_frames for r in runs), default=0),
        "runs_with_few_changes": Counter(
            r.changed_frames for r in runs if r.changed_frames < CHANGES
        ),
    }


def cross():
    """Scan all cross-corpus pairs with the primary activity threshold."""
    esc, urban = clips(ESC), clips(URBAN)
    index = Index()
    counts = Counter()
    per_source = Counter()
    for i, raw in enumerate(audio(ESC, esc)):
        x, rate, _ = decode(raw)
        if len(x) >= minimum_frames(rate):
            counts[rate, x.shape[1]] += 1
            per_source[rate, x.shape[1], esc[i].src] += 1
            index.add(i, x, rate)
    eligible = same = 0
    candidates = {}
    for j, raw in enumerate(audio(URBAN, urban)):
        y, rate, _ = decode(raw)
        if (rate, y.shape[1]) not in counts or len(y) < minimum_frames(rate):
            continue
        eligible += counts[rate, y.shape[1]]
        same += per_source[rate, y.shape[1], urban[j].src]
        hits = index.add(None, y, rate, store=False)
        if hits:
            candidates[j] = hits
    matches = []
    if candidates:
        needed = {i for hits in candidates.values() for i in hits}
        saved = {i: raw for i, raw in enumerate(audio(ESC, esc)) if i in needed}
        for j, raw in enumerate(audio(URBAN, urban)):
            if j not in candidates:
                continue
            y, rate, _ = decode(raw)
            for i, lags in candidates[j].items():
                x, _, _ = decode(saved[i])
                for lag in sorted(lags):
                    for run in compare(x, y, lag, minimum_frames(rate)).runs:
                        matches.append(
                            {
                                "esc": esc[i].name,
                                "urban": urban[j].name,
                                "rate": rate,
                                "lag": lag,
                                "frames": run.frames,
                            }
                        )
    a = Counter(r.src for r in esc)
    b = Counter(r.src for r in urban)
    shared = sorted(a.keys() & b.keys())
    return {
        "all_pairs": len(esc) * len(urban),
        "eligible_pairs": eligible,
        "shared_sources": shared,
        "esc_rows": sum(a[s] for s in shared),
        "urban_rows": sum(b[s] for s in shared),
        "same_source_pairs": sum(a[s] * b[s] for s in shared),
        "eligible_same_source_pairs": same,
        "candidate_pairs": sum(map(len, candidates.values())),
        "active_runs": matches,
    }


if __name__ == "__main__":
    pa.set_memory_pool(pa.system_memory_pool())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(ESC, URBAN, "cross"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for task in [args.task] if args.task else [ESC, URBAN, "cross"]:
        result = cross() if task == "cross" else sparse(task)
        path = OUT / f"{task}_sensitivity.json"
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(path, flush=True)
