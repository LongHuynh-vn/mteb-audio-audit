"""Show what breaks if only the splitter changes and fold indices carry over."""

import json
from pathlib import Path

import mteb
from sklearn.model_selection import GroupKFold, KFold, PredefinedSplit

from audit.protocol import SEEDS, exposed, load


def simulate(clips, task, splitter):
    indices = None
    hits, aligned, nominal = 0, 0, 0
    history = []
    for fold, (a, b) in enumerate(splitter, 1):
        previous = len(a) if indices is None else len(indices)
        labels = clips.label[a].tolist()
        try:
            indices, selected = task._undersample_indices(
                labels, indices, experiment_num=fold - 1
            )
        except IndexError:
            if previous <= len(a):
                raise
            return {
                "first_invalid_fold": fold,
                "train_rows": len(a),
                "carried_positions": previous,
            }
        support = a[selected]
        history.append(
            {
                "train_rows": len(a),
                "carried_positions": previous,
                "positions_unreachable": max(0, len(a) - previous),
            }
        )
        for j, shared, same in exposed(clips, support, b):
            hits += int(bool(shared))
            aligned += int(bool(same))
            query = clips.rows[j]
            nominal += int(
                any(
                    min(clips.rows[i]["end"], query["end"])
                    - max(clips.rows[i]["start"], query["start"])
                    > 1e-6
                    for i in shared
                )
            )
    return {
        "source": hits,
        "source_and_label": aligned,
        "nominal_overlap": nominal,
        "history": history,
    }


def main():
    clips = load("urbansound8K")
    task = mteb.get_task("UrbanSound8k")
    records = {}
    for seed in SEEDS:
        task.seed = seed
        records[seed] = {
            "stock": simulate(
                clips,
                task,
                KFold(5, shuffle=True, random_state=seed).split(clips.label),
            ),
            "shuffle10_carry": simulate(
                clips,
                task,
                KFold(10, shuffle=True, random_state=seed).split(clips.label),
            ),
            "supplied_carry": simulate(
                clips, task, PredefinedSplit(clips.fold).split()
            ),
            "group5_carry": simulate(
                clips, task, GroupKFold(5).split(clips.label, groups=clips.source)
            ),
        }
    ref = json.loads(Path("results/splits/urbansound8K.json").read_text())
    for r in ref["runs"]:
        if r["protocol"] == "stock" and any(
            records[r["seed"]]["stock"][k] != r[k]
            for k in ("source", "source_and_label", "nominal_overlap")
        ):
            raise ValueError("Historical sampler mismatch")
    Path("results/splits/carry.json").write_text(json.dumps(records, indent=2) + "\n")
    for mode in records[42]:
        print(
            mode,
            "first invalid fold by seed",
            [v[mode].get("first_invalid_fold") for v in records.values()],
        )


if __name__ == "__main__":
    main()
