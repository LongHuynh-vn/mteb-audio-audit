"""Exercise every existing classification CV class on the same synthetic inputs."""

import json
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path

from audit.registry import BASE, NEW, PATCHED, ROOT, check_sources, digest


def run_cases():
    import mteb
    import numpy as np
    from datasets import Dataset, DatasetDict
    from mteb.abstasks.classification import AbsTaskClassification
    from mteb.get_tasks import TASK_LIST
    from mteb.models.abs_encoder import AbsEncoder

    if Path(mteb.__file__).resolve().parent != Path.cwd() / "mteb":
        raise ValueError("Wrong imported checkout")

    n = 137
    ids = np.arange(n)
    labels = ids % 3
    x = np.random.default_rng(108).standard_normal((n, 12))
    x[:, 0] += 0.6 * labels
    results = {}

    class SyntheticEncoder(AbsEncoder):
        def encode(self, inputs, **kwargs):
            order = []
            for batch in inputs:
                self.fields = sorted(batch)
                field = next(k for k in ("audio", "video", "text") if k in batch)
                order.extend(int(i) for i in batch[field])
            np.testing.assert_array_equal(order, ids)
            return x

    def trace(cls):
        task = cls(seed=42)
        encoder = SyntheticEncoder()
        inputs = task.input_column_name
        columns = [inputs] if isinstance(inputs, str) else list(inputs)
        data = {col: list(map(str, ids)) for col in columns}
        # Check that unrelated columns are still ignored in legacy tasks.
        data["fold"] = ["unrelated"] * n
        data[task.label_column_name] = labels
        task.hf_subsets = ["default"]
        task.dataset = DatasetDict({task.train_split: Dataset.from_dict(data)})
        task.data_loaded = True
        runs = []
        original = task._run_experiment

        def observe(train, test, x_train, x_test, **kwargs):
            a = np.array(train[columns[0]], dtype=int)
            b = np.array(test[columns[0]], dtype=int)
            np.testing.assert_array_equal(x_train, x[a])
            np.testing.assert_array_equal(x_test, x[b])
            if len(a) != 24 or set(a) & set(b):
                raise ValueError("Unexpected synthetic support")
            metrics, predictions = original(train, test, x_train, x_test, **kwargs)
            runs.append([a.tolist(), b.tolist(), predictions])
            return metrics, predictions

        task._run_experiment = observe
        result = task.evaluate(encoder, split=task.train_split, encode_kwargs={})[
            "default"
        ]
        if (
            len(runs) != task.n_splits
            or sorted(i for _, b, _ in runs for i in b) != ids.tolist()
        ):
            raise ValueError("Missing validation rows")
        return {
            "folds": len(runs),
            "input_fields": encoder.fields,
            "ordered_support_test_predictions_sha256": digest(runs),
            "all_metrics_sha256": digest(result),
            "main_score": result["main_score"],
        }

    for cls in TASK_LIST:
        if (
            issubclass(cls, AbsTaskClassification)
            and cls.is_cross_validation
            and cls.metadata.name not in NEW
        ):
            results[cls.metadata.name] = trace(cls)
    if not results:
        raise ValueError("No CV tasks found")
    return results


def collect(path):
    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        PYTHONPATH=f"{path}{os.pathsep}{ROOT}",
        HF_HUB_OFFLINE="1",
    )
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "audit.legacy", "--collect"],
            cwd=path,
            env=env,
            text=True,
        )
    )


def main():
    check_sources()
    base, modified = collect(BASE), collect(PATCHED)
    if base != modified:
        raise ValueError("Legacy task behavior changed")
    result = {
        "synthetic": True,
        "seed": 42,
        "fixture_rows": 137,
        "tasks": len(base),
        "folds": sum(r["folds"] for r in base.values()),
        "identical": base,
    }
    (ROOT / "results/legacy.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(
        result["tasks"],
        "legacy CV tasks,",
        result["folds"],
        "synthetic folds identical",
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        logging.disable(logging.WARNING)
        warnings.filterwarnings("ignore", message="The task .* is currently in beta.*")
        print(json.dumps(run_cases()))
    else:
        main()
