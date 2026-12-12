# Reproducing the audit

Run from the root of this directory. The recorded run used an Apple M4 Pro, CPU only, Python 3.15.2 and uv 0.13.6. Package versions and wheel hashes are in [uv.lock](uv.lock). The static MTEB dependency list reproduces the pinned base requirements and is tested against its source. Results are derived from specified public data revisions. Respect the source terms before downloading. Keep the entire `.local/` directory private. To prepare a fresh, audio-free review copy, run `sh scripts/export.sh`. This copies only allowlisted, checksummed files into a new `review/` folder.

## Verify the archived results without audio

```sh
sh scripts/reproduce.sh verify
```

This uses only the Python standard library. It checks the SHA-256 inventory, ordered row fingerprints, disjoint supports, eight-shot quotas, exact test coverage, fold assignments, source counts, the seed 42 waveform pair inventory, trained-probe prediction hashes and the accuracy aggregations. The checksums protect against accidental changes. They do not authenticate the author or prove model execution. The raw audio, features and model weights are excluded.

## Install and test the upstream change

```sh
sh scripts/setup.sh
sh scripts/reproduce.sh checks
```

The first command fetches the exact commit via Git into `.local/upstream`, creates a separate local checkout under `.local/patched`, applies the two proposed changes, installs the frozen environment and compares registry snapshots. It does not update an existing checkout to another revision. Use a fresh directory to change pins. The second command exercises every existing cross-validation classification task on a synthetic fixture. It replays the live sampler on the archived metadata, rechecks matched predictions, conditional results and patch replay summaries, then runs the audit tests. See [the upstream test instructions](upstream/TESTS.md) for standalone MTEB tests and logs of coverage. The checkout comparison uses a temporary local index. No GitHub credentials or remote writes are required.

## Rebuild from source data

Run these in a fresh copy. They regenerate results in place. Maintain the archived copy for comparison. Numerical kernels, CPU architecture, library builds and decoder choices can affect hashes or marginal predictions.

```sh
sh scripts/reproduce.sh core
sh scripts/reproduce.sh scope
```

Use `sh scripts/reproduce.sh all` for both. The core path verifies 7,771,406,419 bytes in 18 public Parquet shards against [the pinned shard list](shards.tsv), fetches two public checkpoints, and downloads small metadata references. Scope checks include additional public audio for selected MAEB tasks. Allow space for datasets, dependencies and intermediate caches. The scripts use `nice -n 15`, bounded batches, single-thread numerical libraries and up to three concurrent refit workers. Neural extraction uses at most three Torch threads. The commands run sequentially for predictable memory use. During the recorded run, some independent stages overlapped.

* **Data and folds.** `audit.fetch` checks whole files against Hub LFS SHA-256. `audit.protocol` verifies the ordered metadata projections, checks ESC-50 against the original CSV and writes the sampled support and test indices. `audit.carry` isolates the failure from applying historical sampling positions to unequal supplied folds. `audit.loader` independently reads the projected columns using Hugging Face Datasets. The original source CSV and soundata checksum comparison is in `audit.wave_provenance`.
* **Embeddings and scores.** `audit.encode` extracts and locally caches each shard with row and weight digests. `audit.score` uses the unscaled matrices and standard MTEB classifier settings. `audit.convergence` refits any remaining warning cases with a higher cap. Its separate `--matched` option reruns all three ESC-50 YAMNet replacement seeds and both draws. `audit.purge` is an additional sensitivity that skips training sources present in each supplied test fold.
* **Evaluator replay.** `audit.replay` exercises both installed checkouts in separate processes. The row-ID pass intercepts scoring to compare every selected training and test row at all 11 seeds. A second pass feeds cached features back through the evaluator and unmodified classifier at seed 42. The comparison checks predictions, warning counts and fold-mean scores. The earlier audio encoding stage and this evaluator replay are separate runs.
* **Waveforms.** `audit.wave` checks both corpora using full native-rate, multichannel decoded samples. `audit.wave_sensitivity` examines the activity criterion and cross-corpus matches. `audit.wave_protocols` intersects verified pairs with the individual sampled folds.
* **Matched comparisons.** `audit.matched_run` checks independent support reconstructions, retains checkpoints for completed seeds, and emits predictions for stock, placebo and targeted arms. `audit.matched_verify` recomputes summaries and checks the stock arms. `audit.matched_wave` stratifies the UrbanSound8K results by verified waveform exposure.
* **Scope.** `audit.scope` fetches public metadata by byte range, `audit.scope_gtzan` and `audit.scope_repeats` perform selected waveform checks, and `audit.music` runs the separate exploratory GTZAN probe. This is independent of the two proposed task versions.

The optional native decoder checks use local FFmpeg shared libraries. See [encoder notes](docs/encoders.md). They are separate from the portable core runner.

## Reading the files

All paths below are under `results/`. Rows are zero-based in the pinned shard order and folds are one-based. The first column of each `splits/*_rows.csv` joins to row IDs in the gzip CSV manifests. Support rows occur in sampler order. Each query has one prediction per seed and protocol. A stored 500-iteration prediction is copied from the original if that fit had already converged. `convergence/` contains only the additional refits in its prediction files, with aggregate results combining them with prior converged fits. `purge/` contains all selected supports and predictions only for changed folds. In matched CSVs the two replacement columns hold space-separated predictions in draw order.

Protocol accuracies and contrasts in `scores/` are fractions. Multiply a difference by 100 for percentage points. Matched outputs use percentages and percentage points as indicated by key names. A blank comparison or a null subgroup means there were no applicable observations. Use `verify` on the archived run and `checks` on regenerated results. A fresh run does not update the archival checksums.
