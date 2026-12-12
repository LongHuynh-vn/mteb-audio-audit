# Evidence and limits of the audio split audit

**Decision.** Propose an opt-in comparison using the supplied fold assignments. Preserve the standardized shuffled probes and all historical scores. Discuss stricter exclusions separately. The supplied folds remove the label-aligned source overlap we measured. They do not guarantee isolation of every waveform.

## How a recording enters the support

The pinned [UrbanSound8k](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/tasks/classification/zxx/urban_sound8k.py) and [ESC50](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/tasks/classification/zxx/esc50.py) classes both enable cross-validation on `train`. They inherit [five shuffled folds and a quota of eight examples per label](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/abstasks/classification.py#L109-L120). The UrbanSound8k file ends with a free function named `dataset_transform`. It is outside the task class. Neither class subsamples the full input before splitting. We traced the ordered selections and test rows through the actual evaluator on all 11 seeds.

Each round trains on just 80 UrbanSound8K clips or 400 ESC-50 clips. Multiple excerpts can share a recording ID. A shuffled split can place one in training and another in testing. Only the selected training examples count here. Frozen embeddings are computed once. Training here refers to the linear probe.

[The 18 input files](shards.tsv) passed their pinned SHA-256 checks. All 10,732 embedded WAV files matched [independent soundata checksum manifests](results/wave/provenance.json). PyArrow and Datasets yielded the same row order. The original ESC-50 CSV matched all fields by filename. The UrbanSound8K release CSV agreed in order and to microsecond precision, including the unusual timing offsets. The two datasets share 94 Freesound IDs, so they cannot be treated as independent samples of source material.

## Why the timestamp count is misleading

At seed 42 the selected UrbanSound8K supports and queries gave 1,371 directed same-source pairs. In the first six examples examined during discovery, the audio agreed two seconds apart. We extended this to all pairs, including different-ID controls. See [the full algorithm, sensitivity and exceptions](docs/waveforms.md).

* The 4,040 consecutive slice pairs in the corpus advance by 0.5 seconds in metadata. At a two-second hop, 4,037 share two seconds of identical decoded samples. The other three are compressed and highly correlated at that offset.
* At the nominal timestamp offsets, **no** flagged stock pair matched for 100 ms. The longest exact run there was three frames. Searching integer lags found 86 qualifying held-out clips. All 69 adjacent cases matched at the two-second hop.
* Of the 86, 84 had the same label as the matched training clip and two did not. One drilling support shared 297,922 stereo frames at 96 kHz with a jackhammer query. Repeated engine audio can match at multiple lags. Equal samples establish signal reuse without proving the original recording time.
* ESC-50 had no active sample match. With an activity criterion as loose as one sample change, 408 stock queries matched. Those runs changed only one to eight times. The analysis retains this negative control and the primary threshold of at least 32 frame changes within one 256-frame block.

## What changes with the split?

The [main table](README.md#two-different-questions) gives the reporting metric, mean fold accuracy. The following table separates variation over seeds from sensitivity to query composition. The last column uses equal weight per clip. Its conditional interval resamples source IDs, preserving the predictions across all ten seeds. Intervals exclude retraining uncertainty and cannot be interpreted as guarantees for other data or models.

| Stock minus supplied, points | Seed 42 | Fold-mean range, seeds 0 to 9 | Pooled mean and source percentiles, seeds 0 to 9 |
|---|---:|---:|---:|
| UrbanSound8K, YAMNet | +4.91 | +1.51 to +4.60 | +3.61 [2.61, 4.69] |
| UrbanSound8K, VGGish | +3.71 | +1.41 to +4.46 | +2.85 [1.81, 3.99] |
| ESC-50, YAMNet | +1.50 | +1.45 to +3.45 | +2.41 [1.73, 3.09] |
| ESC-50, VGGish | +4.05 | +2.85 to +5.65 | +4.08 [3.20, 4.98] |

The data support three narrower conclusions.

1. **The difference survives matched fold counts.** With fresh sampling indices on both sides, the ten-fold shuffled UrbanSound8K comparison still exceeds the supplied version by 3.69 points for YAMNet and 3.40 for VGGish. The analogous five-fold ESC-50 differences are 1.92 and 3.42. [Source grouping and additional exclusions](docs/protocols.md) change the result again.
2. **Access to the same recording affects a fitted probe.** In [the paired comparison](docs/matched.md) changing which same-label supports are removed, while inserting identical donors, changes accuracy. All original queries stay in the denominator. The largest placebo movement from baseline was 0.07 points in absolute value. The sign can reverse for the small cross-label-only subgroup.
3. **Exact copies do not explain the entire sensitivity.** Among 26,196 UrbanSound8K query-seed observations in the matched logistic study, 3,365 share a source, and 228 have an exact active segment. The latter have large within-group contrasts of 31.80 and 30.48 points but account for only 0.277 and 0.265 points of the total contrasts. The other exposed cases contribute 2.628 and 3.016. [This breakdown](results/matched_wave/urbansound8K.json) is exploratory. The intervention removes all same-source supports jointly.

## Numerical checks

We used [the two MTEB wrappers](docs/encoders.md), their pinned weight digests, CPU inference, unscaled features, and the task's default logistic regression. Both wrappers use AudioSet-related pretraining and a similar spectral front end. Pretraining overlap was not measured.

* **Optimization.** Of 1,210 original protocol fits, 297 produced convergence warnings at 100 iterations. Refitting warning cases at 500 left 164 warnings, all on ESC-50 YAMNet. All [164 subsequent fits](results/convergence/esc50_yamnet.json) converged within 863 steps at a cap of 2,500. The ten-seed ESC-50 YAMNet stock-minus-supplied gap moved from 2.41 to 2.25 points. Other gaps moved by less than 0.01 points.
* **Matched refits.** Every original ESC-50 YAMNet fit in the matched study warned at 100 iterations. The [full 2,500-iteration sensitivity](results/convergence/esc50_yamnet_matched.json) converged for all 2,751 fits and gave 1.31 points [0.89, 1.76], compared with 1.16 [0.76, 1.58] at the default. ESC-50 VGGish gave 2.54 points at 500. Both UrbanSound8K controls had identical predictions at 100 and 500.
* **Decoder.** We compared SoundFile with the Datasets decoder on every clip. All ESC-50 values agreed. Eight UrbanSound8K MS ADPCM clips differed. [Re-encoding those eight](results/encoders/sensitivity_urbansound8K.json) changed 34 of 480,260 YAMNet predictions and 53 of 480,260 VGGish predictions at 100 iterations, with zero changes in the stock seed 42 runs. The largest individual protocol/seed accuracy shift was 0.023 points. This check covers the protocol scores. The matched interventions use the original SoundFile features.
* **Cross-checks.** The seed 42 MTEB evaluator reproduced every stock and proposed prediction from the separate scorer. The nominal score inputs were cached embeddings in this pass. The [audit verifier](audit/verify.py) works without audio. It can detect discrepancies between manifests, replay digests and predictions. It cannot certify the audio content or recompute model weights.

## Upstream choices

[The classifier patch](upstream/01-predefined-folds.patch) supports an optional fold column. A direct splitter swap fails on all eleven tested UrbanSound8K seeds because of stale sampling positions. [The versioned tasks](upstream/02-audio-tasks.patch) use the supplied folds and leave the old registrations intact. The patch excludes fold IDs and labels from the new encoder path. See the [failure reproduction](results/splits/carry.json) and [upstream validation](upstream/TESTS.md).

At seed 42 the supplied UrbanSound8K split has zero selected waveform exposures. Across seeds 0 through 9 it has eleven, all with different labels. Five source IDs cross the supplied folds, and eleven exact corpus pairs span different source IDs. Even grouping by source alone leaves three exact query-seed exposures across the ten seeds. The [linked-source control](docs/protocols.md#can-the-supplied-queries-be-preserved-without-any-known-overlap) blocks both mechanisms at the cost of changing which clips can train the probe.

[Registry snapshots](results/registry.json) agree for 2,127 pre-existing registrations, 1,584 default selections and 87 benchmark memberships. Across [47 existing CV tasks and 233 synthetic folds](results/legacy.json), both checkouts returned identical selected rows, predictions and metrics. The fixture bypasses task-specific raw data preparation. We did not rerun every historical score. The task dates and inconsistent license metadata still need maintainer review.

The [verification runner](scripts/reproduce.sh) passed twice, including from a fresh copy without the audio cache. It verified all 1,210 protocol folds, 99 waveform exposure summaries, matched predictions and supplementary checks, with 70 audit tests passing and five upstream deprecation warnings. The [targeted upstream suite](upstream/TESTS.md) passed 3,847 tests, skipped 11 citation cases and emitted 2,136 warnings. The changed upstream files passed targeted lint, formatting and type checks. This covers selected offline tests. Full upstream CI and remote task loading remain unverified.

The [11-task MAEB audit](docs/scope.md) and [GTZAN intervention](docs/music.md) are separate from the proposed changes. Whole-clip duplication is already discussed upstream. We found neither evidence for a leaderboard-wide effect nor a reason to revise archived results.
