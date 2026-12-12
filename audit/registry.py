"""Compare MTEB registries, default selections and benchmark memberships offline."""

import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".local/upstream"
PATCHED = ROOT / ".local/patched"
PIN = "b3cba989d99f334fc076b3153e46172607e10535"
PATCHES = [
    ROOT / "upstream/01-predefined-folds.patch",
    ROOT / "upstream/02-audio-tasks.patch",
]
TASKS = {"ESC50": 5, "UrbanSound8k": 10}
NEW = [name + ".v2" for name in TASKS]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_sources():
    for repo in [BASE, PATCHED]:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        )
        if head.strip() != PIN:
            raise ValueError(f"{repo.name} is on the wrong base revision")
    subprocess.run(
        ["git", "--no-optional-locks", "diff", "--quiet", "HEAD"], cwd=BASE, check=True
    )
    # Apply both patches to a disposable Git index. Leave both checkouts untouched.
    with tempfile.TemporaryDirectory(dir=ROOT / ".local") as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        for args in [
            ["read-tree", PIN],
            ["apply", "--cached", *PATCHES],
            ["diff", "--quiet"],
        ]:
            subprocess.run(["git", *args], cwd=PATCHED, env=env, check=True)


def ref(task):
    # Aggregates can also contain scoped task objects in their metadata.
    return (task.metadata.name, task.hf_subsets, task.eval_splits)


def snapshot():
    import mteb
    from mteb.benchmarks.benchmark import CustomGrouping
    from mteb.get_tasks import TASK_LIST

    if Path(mteb.__file__).resolve().parent != Path.cwd() / "mteb":
        raise ValueError("Wrong imported checkout")
    tasks = {
        cls.metadata.name: digest(
            [
                cls.__module__,
                cls.__name__,
                cls.metadata.model_dump(mode="json", fallback=ref),
            ]
        )
        for cls in TASK_LIST
    }
    default = [t.metadata.name for t in mteb.get_tasks()]
    benchmarks = {}
    for bench in mteb.get_benchmarks():
        benchmarks[bench.name] = {
            "tasks": [ref(t) for t in bench.tasks],
            "groups": {
                group.name: {g.label: [ref(t) for t in g.tasks] for g in group.groups}
                for group in bench.aggregations
                if isinstance(group, CustomGrouping)
            },
        }

    if Path.cwd() == PATCHED:
        if [t.metadata.name for t in mteb.get_tasks(tasks=NEW)] != NEW:
            raise ValueError("Named beta lookup failed")
        for name, count in TASKS.items():
            old, new = mteb.get_task(name), mteb.get_task(name + ".v2")
            if not (
                name in default
                and old.fold_column_name is None
                and old.n_splits == 5
                and not old.metadata.superseded_by
                and new.metadata.is_beta
                and new.metadata.adapted_from == [name]
                and old.is_cross_validation
                and new.is_cross_validation
                and new.input_column_name == old.input_column_name == "audio"
                and new.label_column_name == old.label_column_name
                and new.metadata.dataset == old.metadata.dataset
                and old.metadata.descriptive_stats is not None
                and new.metadata.descriptive_stats == old.metadata.descriptive_stats
                and new.fold_column_name == "fold"
                and new.n_splits == count
                and new.samples_per_label == old.samples_per_label == 8
            ):
                raise ValueError(f"Unexpected task configuration for {name}")
    return {"tasks": tasks, "default": default, "benchmarks": benchmarks}


def collect(repo):
    # Avoid sharing module caches, registries or mutable metadata between snapshots.
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONHASHSEED="0", HF_HUB_OFFLINE="1")
    data = subprocess.check_output(
        [sys.executable, "-BP", __file__, "--snapshot"], env=env, cwd=repo
    )
    return json.loads(data)


def main():
    check_sources()
    before, after = collect(BASE), collect(PATCHED)
    if set(after["tasks"]) - set(before["tasks"]) != set(NEW):
        raise ValueError("Unexpected task additions")
    for name in NEW:
        del after["tasks"][name]
    for field in before:
        if before[field] != after[field]:
            raise ValueError(f"Existing {field} changed")

    membership = {
        name: [
            bench
            for bench, b in after["benchmarks"].items()
            if name in {t[0] for t in b["tasks"]}
        ]
        for name in [*TASKS, *NEW, "UrbanSound8KT2ARetrieval"]
    }
    report = {
        "revision": PIN,
        "patch_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PATCHES
        },
        "unchanged": {
            field: {"count": len(data), "sha256": digest(data)}
            for field, data in before.items()
        },
        "added_beta_tasks": NEW,
        "benchmark_membership": membership,
    }
    output = ROOT / "results/registry.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(output.relative_to(ROOT))


if __name__ == "__main__":
    if sys.argv[1:] == ["--snapshot"]:
        logging.disable(logging.WARNING)
        warnings.filterwarnings("ignore", message="The task .* is currently in beta.*")
        print(json.dumps(snapshot()))
    else:
        main()
