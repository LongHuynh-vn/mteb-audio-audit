# Predefined folds for MTEB classification

The patches target [MTEB at b3cba989](https://github.com/embeddings-benchmark/mteb/tree/b3cba989d99f334fc076b3153e46172607e10535). Apply them in numerical order.

1. [Shared evaluator and regression tests](01-predefined-folds.patch). Cross-validation tasks opt in by setting `fold_column_name`. The column must contain all integer IDs from 1 through `n_splits`. The evaluator holds each ID out once, preserves dataset order, and starts sampling from a fresh list of eligible rows with the task seed each time. It removes the fold column before scoring and hides labels from the encoder on this path. Existing tasks keep their shuffled splits and carry the previous permutation forward.
2. [Two beta tasks](02-audio-tasks.patch). Request `mteb.get_task("UrbanSound8k.v2")` for ten folds or `mteb.get_task("ESC50.v2")` for five. Each uses eight examples per label and averages the fold scores equally. These are few-shot evaluations. Both datasets contain source identifiers that span folds under different labels. Neither beta task supersedes an existing task.

## Reproduce the checks

Start at the audit root with the pinned checkout at `.local/upstream` and the audit environment installed. Run this block once if `.local/patched` does not yet exist.

```sh
(
  set -e
  nice -n 15 git clone --no-hardlinks .local/upstream .local/patched
  cd .local/patched
  for patch in ../../upstream/01-predefined-folds.patch ../../upstream/02-audio-tasks.patch
  do
    git apply --check --whitespace=error "$patch"
    git apply --intent-to-add "$patch"
  done
  git diff --check
)
```

The next block uses the audit environment and disables downloads, plugin autoload and pytest retries. No audio or external model weights are required.

```sh
(
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=1
  export RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  nice -n 15 uv run --frozen --no-sync python -m audit.registry
  export VIRTUAL_ENV="$PWD/.venv" PATH="$PWD/.venv/bin:$PATH"
  cd .local/patched
  export PYTHONPATH="$PWD"
  set -- mteb/abstasks/classification.py mteb/tasks/classification/zxx/__init__.py \
    mteb/tasks/classification/zxx/esc50.py mteb/tasks/classification/zxx/urban_sound8k.py
  nice -n 15 ruff format --check "$@" tests/test_abstasks/test_undersampling.py
  nice -n 15 ruff check "$@" tests/test_abstasks/test_undersampling.py
  nice -n 15 ty check --python "$VIRTUAL_ENV" "$@"
  nice -n 15 mypy --follow-imports=silent --cache-dir=../patch-mypy "$@"
  nice -n 15 python -m pytest -o addopts="" --disable-warnings -q -rs --tb=short \
    tests/test_abstasks/test_undersampling.py tests/test_abstasks/test_classification_scores.py \
    tests/test_get_tasks.py tests/test_tasks/test_metadata.py \
    tests/test_tasks/test_task_quality.py tests/test_validate_metadata
)
```

## Local results

On Python 3.15.2, a fresh application of both patches passed 3,847 tests. Eleven existing benchmark citation tests skipped because their benchmarks lack BibTeX entries. Pytest reported 2,136 warnings. Ruff, ty and mypy passed on the files shown. This was a targeted offline run with the audit lockfile. Full upstream CI, remote dataset loading and publication checks remain outside this run.

The new tests pin training and evaluation rows for the same 22-row fixture with and without the opt-in. The supplied training pools have 18, 14, 17 and 17 rows. At seed 77 the sampler reaches the last eligible row in all four. The test catches carrying a permutation into a smaller pool, omitting new rows after growth, and reusing a permutation across equal-size pools. Separate cases reject missing IDs, negative IDs, fractional values and nulls.

[The registry check](../audit/registry.py) verifies the two checkout revisions and compares tracked files against the applied patches using a temporary Git index. It imports each checkout in a separate process. [The result](../results/registry.json) records identical class and metadata signatures for all 2,127 existing tasks, the same 1,584 default tasks in order, and unchanged task, subset, split and custom group membership for all 87 benchmarks. The only additions are the two beta registrations. See [the evaluator replay](../audit/replay.py) for the separate check on the pinned data.

## Metadata provenance

Both versions use the same dataset revisions, input rows and labels as their predecessors. Their descriptive statistics files are byte-for-byte copies of the corresponding existing files. The collection dates are inherited from MTEB and remain unverified. In particular, the ESC-50 date in MTEB is later than the [2015 publication](https://doi.org/10.1145/2733373.2806390).

The beta metadata uses the original authors' CC BY-NC 3.0 labels for [UrbanSound8K](https://urbansounddataset.weebly.com/) and [ESC-50](https://github.com/karolpiczak/ESC-50#license). Both legacy task definitions say CC BY-NC-SA 3.0. The [pinned UrbanSound8K card](https://huggingface.co/datasets/mteb/urbansound8K/blob/5b3867ddd7583a24871acdf6eb5494696ddd4cbc/README.md) says CC BY-NC 4.0 and the [pinned ESC-50 card](https://huggingface.co/datasets/mteb/esc50/blob/31ea534771aaf92c116698355e5cdc2ffda4bb6d/README.md) lists attribution and noncommercial use without a version. Flag these differences for review. The patches contain no recordings.
