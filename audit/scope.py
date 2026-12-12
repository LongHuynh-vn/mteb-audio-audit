"""Audit membership, task-specific preprocessing and support overlap in MAEB."""

import hashlib
import inspect
import json
import re
import subprocess
from collections import Counter
from copy import copy
from pathlib import Path

from sklearn.model_selection import KFold

from audit.scope_gtzan import GT_GROUPS, OUT, write_metadata
from audit.scope_hub import card, projection

PIN = "b3cba989d99f334fc076b3153e46172607e10535"
ROOT = Path(".local/upstream").resolve()

# Only metadata. Some adjacent strings are included to coalesce HTTP ranges.
COLUMNS = {
    "GTZANGenre": ["audio.path", "label"],
    "BeijingOpera": ["audio.path", "label"],
    "MridinghamTonic": ["audio.path", "label"],
    "CREMA_D": ["audio.path", "label"],
    "IEMOCAPGender": ["file", "gender"],
    "VoxCelebSA": ["audio.path", "file", "instruction", "label"],
    "VoxPopuliLanguageID": ["audio.path", "language"],
    "CommonLanguageAgeDetection": ["client_id", "path", "sentence", "age"],
    "BirdCLEF": ["primary_label", "recording.path", "collection", "rating", "url"],
    "MInDS14": ["audio.path", "intent_class", "path"],
    "SIBFLEURS": [
        "audio.path",
        "category",
        "gender",
        "speaker_id",
        "fleurs_id",
        "language",
        "sentence",
        "filename",
    ],
}

TRANSFORMS = {
    "IEMOCAPGender": "encode gender",
    "CommonLanguageAgeDetection": "filter age and stratify test up to 2048",
    "VoxCelebSA": "remove Disagreement and move test to train",
    "VoxPopuliLanguageID": "filter decoded audio for finite values and at least 500 samples",
}


def splits(task, rows, seed=42, test=None):
    """Delegate support selection, including index carry-over, to pinned MTEB."""
    task = copy(task)
    task.seed = seed
    if task.is_cross_validation:
        folds = KFold(task.n_splits, shuffle=True, random_state=seed).split(rows)
    else:
        if test is None:
            raise ValueError("Separate test set required")
        folds = [(range(len(rows)), range(len(test)))] * task.n_experiments
    idxs = None
    runs = []
    for i, (train, held) in enumerate(folds):
        labels = [rows[j][task.label_column_name] for j in train]
        idxs, chosen = task._undersample_indices(labels, idxs, experiment_num=i)
        support = [int(train[j]) for j in chosen]
        runs.append({"fold": i + 1, "support": support, "test": list(map(int, held))})
    return runs


def tasks_and_membership():
    import mteb

    if not Path(mteb.__file__).resolve().is_relative_to(ROOT):
        raise ValueError("Expected the pinned editable checkout")
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PIN:
        raise ValueError("Unexpected MTEB revision")
    subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", "mteb"], check=True
    )
    names = ("MAEB(v1)", "MAEB(v1, audio-only)")
    membership = {}
    identities = []
    for name in names:
        tasks = mteb.get_benchmark(name).tasks
        grouped = {}
        for task in tasks:
            grouped.setdefault(task.metadata.type, []).append(task.metadata.name)
            if task.metadata.name == "FSD2019Kaggle" and task.hf_subsets != ["curated"]:
                raise ValueError("Unexpected FSD subset")
        membership[name] = {"tasks": len(tasks), "by_type": grouped}
        identities.append(
            {
                t.metadata.name: t
                for t in tasks
                if t.metadata.type == "AudioClassification"
            }
        )
    if not set(identities[0]) == set(identities[1]) == set(COLUMNS):
        raise ValueError("The audio classification inventory changed")
    return identities[0], membership


def groups(name, rows):
    """Only compare explicit identifiers within one subset. Exclude missing keys."""
    columns = {
        "GTZANGenre": GT_GROUPS,
        "CommonLanguageAgeDetection": ["client_id", "path", "sentence"],
        "BirdCLEF": ["recording.path", "url"],
        "MInDS14": ["path"],
        "SIBFLEURS": ["filename", "speaker_id", "fleurs_id", "sentence"],
    }
    if name == "SIBFLEURS":
        for r in rows:
            r["speaker_prompt"] = (
                (r["speaker_id"], r["fleurs_id"])
                if r["speaker_id"] not in (None, -1)
                and r["fleurs_id"] not in (None, -1)
                else None
            )
        return [*columns[name], "speaker_prompt"]
    if name in columns:
        return columns[name]
    if name in ("BeijingOpera", "MridinghamTonic"):
        for r in rows:
            r["leading_id"] = r["audio.path"].split("__")[0]
        return ["audio.path", "leading_id"]
    if name == "CREMA_D":
        for r in rows:
            actor, prompt, _, _ = r["audio.path"].split("_")
            if not re.fullmatch(r"\d{4}", actor):
                raise ValueError("Unexpected actor ID")
            r.update(actor=actor, prompt=prompt, actor_prompt=(actor, prompt))
        return ["audio.path", "actor", "prompt", "actor_prompt"]
    if name == "IEMOCAPGender":
        for r in rows:
            dialogue, utterance = r["file"].rsplit("_", 1)
            if (
                not re.match(r"Ses0[1-5][FM]_", dialogue)
                or utterance[0] != r["gender"][0]
            ):
                raise ValueError("Unexpected dialogue ID or speaker suffix")
            r.update(dialogue=dialogue, speaker=(dialogue[:5], utterance[0]))
        return ["file", "dialogue", "speaker"]
    if name == "VoxCelebSA":
        for r in rows:
            m = re.fullmatch(r"(id\d{5})_([\w-]{11})_\d{5}", r["file"])
            if not m or r["audio.path"] != r["file"] + ".flac":
                raise ValueError("Unexpected clip ID")
            r.update(speaker=m[1], video=m[2])
        return ["file", "video", "speaker"]
    raise ValueError(name)


def overlap(train, test, runs, key, label):
    """Count held-out observations once per experiment, even with multiple hits."""

    def value(r):
        v = r[key]
        return v if v not in (None, "", -1) else None

    known = {value(r) for r in test} - {None}
    count = both = queries = missing = 0
    for fold in runs:
        supported = {(value(train[i]), train[i][label]) for i in fold["support"]}
        identifiers = {v for v, _ in supported} - {None}
        for j in fold["test"]:
            v = value(test[j])
            queries += 1
            if v is None:
                missing += 1
            elif v in identifiers:
                count += 1
                both += (v, test[j][label]) in supported
    return {
        "test_groups": len(known),
        "queries": queries,
        "missing": missing,
        "shared": count,
        "same_label": both,
    }


def prepare(task, raw):
    """Run the actual metadata transforms on projections that include all inputs."""
    from datasets import Dataset, DatasetDict

    name = task.metadata.name
    if name == "VoxPopuliLanguageID":
        raise ValueError("Requires decoded audio")
    if name not in TRANSFORMS:
        return raw
    task = copy(task)
    task.dataset = DatasetDict({k: Dataset.from_list(v) for k, v in raw.items()})
    task.dataset_transform()
    return {k: v.to_list() for k, v in task.dataset.items()}


def evaluate_subset(task, dataset, subset):
    name = task.metadata.name
    splits_wanted = {
        "CommonLanguageAgeDetection": ["train", "test", "validation"],
        "VoxCelebSA": ["test"],
    }.get(name, ["train"])
    raw = {}
    shards = []
    for split in splits_wanted:
        raw[split], sources = projection(dataset, subset, split, COLUMNS[name])
        shards.extend(sources)
    result = {
        "subset": subset,
        "raw_rows": {k: len(v) for k, v in raw.items()},
        "shards": shards,
    }
    if name == "VoxPopuliLanguageID":
        result.update(
            status="see voxpopuli.json for decoded filter and support counts",
            available_paths=sum(r["audio.path"] is not None for r in raw["train"]),
        )
        return result

    data = prepare(task, raw)
    train = data[task.train_split]
    test = data[task.metadata.eval_splits[0]]
    if name == "GTZANGenre":
        from audit.protocol import SEEDS

        all_runs = {seed: splits(task, train, seed) for seed in SEEDS}
        write_metadata(train, all_runs)
        runs = all_runs[42]
    else:
        runs = splits(task, train, test=test)

    keys = groups(name, train)
    if train is not test:
        groups(name, test)
    label = task.label_column_name
    if name == "SIBFLEURS":
        # These are ID fields. One ID may carry multiple gender tags.
        known = {r["speaker_id"] for r in train} - {None, -1}
        result["speaker_ids_with_multiple_gender_tags"] = sum(
            len({r["gender"] for r in train if r["speaker_id"] == k}) > 1 for k in known
        )
        if len({r["fleurs_id"] for r in train}) != len(
            {r["sentence"] for r in train}
        ) or len({r["fleurs_id"] for r in train}) != len(
            {(r["fleurs_id"], r["sentence"]) for r in train}
        ):
            raise ValueError("Check prompt identifiers and text separately")
    result.update(
        status="selected",
        class_sizes=sorted(Counter(r[label] for r in train).values()),
        label_sha256=hashlib.sha256(
            json.dumps([r[label] for r in train], separators=(",", ":")).encode()
        ).hexdigest(),
        train_rows=len(train),
        test_rows=len(test),
        classes=len({r[label] for r in train}),
        support_sizes=[len(f["support"]) for f in runs],
        split_sha256=hashlib.sha256(
            json.dumps(runs, separators=(",", ":")).encode()
        ).hexdigest(),
        overlap={key: overlap(train, test, runs, key, label) for key in keys},
    )
    return result


def evaluate_task(task):
    name = task.metadata.name
    ds = task.metadata.dataset
    dataset = card(name, ds["path"], ds["revision"])
    if task.seed != 42 or task.samples_per_label != 8 or task.n_splits != 5:
        raise ValueError("Unexpected task defaults")
    if (task.dataset_transform.__qualname__ != "AbsTask.dataset_transform") != (
        name in TRANSFORMS
    ):
        raise ValueError("Recheck preprocessing")
    info = dataset["cardData"]["dataset_info"]
    if isinstance(info, list):
        info = info[0]
    subsets = [evaluate_subset(task, dataset, s) for s in task.hf_subsets]
    values = {}
    for s in subsets:
        for key, summary in s.get("overlap", {}).items():
            values.setdefault(key, Counter()).update(summary)
    stats = ROOT / f"mteb/descriptive_stats/AudioClassification/{name}.json"
    upstream = {
        split: {
            "samples": v["num_samples"],
            "unique_audios": v["audio_statistics"]["unique_audios"],
        }
        for split, v in json.loads(stats.read_text()).items()
    }
    return {
        "source": str(Path(inspect.getfile(type(task))).resolve().relative_to(ROOT)),
        "dataset": ds,
        "upstream_stats": upstream,
        "features": [f["name"] for f in info["features"]],
        "columns_read": COLUMNS[name],
        "excluded_configs": sorted(
            {c["config_name"] for c in dataset["cardData"]["configs"]}
            - set(task.hf_subsets)
        ),
        "transform": TRANSFORMS.get(name, "none"),
        "cv": task.is_cross_validation,
        "experiments": task.n_splits
        if task.is_cross_validation
        else task.n_experiments,
        "label": task.label_column_name,
        "eval_split": task.metadata.eval_splits,
        "overlap": values,
        "subsets": subsets,
    }


def main():
    from datasets import disable_progress_bars

    disable_progress_bars()
    tasks, membership = tasks_and_membership()
    inventory = {}
    for name, task in tasks.items():
        inventory[name] = evaluate_task(task)
        print(name, len(inventory[name]["subsets"]), flush=True)
    result = {
        "mteb": PIN,
        "membership": membership,
        "seed": 42,
        "shots": 8,
        "classification": inventory,
    }
    (OUT / "maeb.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
