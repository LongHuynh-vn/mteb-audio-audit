# When an audio classifier trains on the test recording

In MTEB's eight-shot `UrbanSound8k` evaluation, **86 of 8,732 test clips shared an exact active waveform segment with a selected training clip** at seed 42. A broader pattern matters more for prediction. Across three seeds, removing access to the query's recording reduced accuracy relative to a same-label placebo by **2.91 points for YAMNet and 3.28 for VGGish**. About nine tenths of each contrast came from queries with no detected exact segment in their support.

This audit targets [MTEB b3cba989](https://github.com/embeddings-benchmark/mteb/tree/b3cba989d99f334fc076b3153e46172607e10535), checked on 12 December 2026. A support clip is one of the eight examples per label actually used to fit a classifier. Each test clip counts once per seed, even when several support clips match.

[Technical report](REPORT.md) · [Verify the results](REPRODUCE.md) · [Analysis plan](PLAN.md) · [Waveform evidence](docs/waveforms.md) · [Matched controls](docs/matched.md) · [Proposed changes](upstream/TESTS.md)

## Two different questions

**How much does the protocol matter?** Stock MTEB shuffles individual clips into five folds. The proposed versions use the supplied folds and start each round with fresh sampling indices. Both versions use frozen neural embeddings and eight examples per label. All figures below are unweighted mean fold accuracies, averaged over seeds 0 through 9. Differences are percentage points computed before rounding.

| Task and encoder | Stock | Supplied | Stock minus supplied | Same fold count and sampling rule¹ |
|---|---:|---:|---:|---:|
| [UrbanSound8K, YAMNet](results/scores/urbansound8K_yamnet.json) | 72.30% | 68.66% | +3.64 | +3.69 |
| [UrbanSound8K, VGGish](results/scores/urbansound8K_vggish.json) | 66.25% | 63.35% | +2.90 | +3.40 |
| [ESC-50, YAMNet](results/scores/esc50_yamnet.json) | 81.01% | 78.60% | +2.41 | +1.92 |
| [ESC-50, VGGish](results/scores/esc50_vggish.json) | 66.11% | 62.03% | +4.08 | +3.42 |

¹ Shuffled minus supplied, with fresh sampling indices on both sides. Use ten folds on UrbanSound8K and five on ESC-50. Each contrast was positive at all ten seeds. Comparing partitions also changes fold difficulty, class composition and the available training clips. These are protocol differences.

**Does access to the same recording help at fixed queries?** We kept every test clip and its fold fixed. For an exposed query, we replaced all supports from its source with other clips of the same labels. The placebo replaced equally many other supports of those labels using the very same donors. We refit the logistic probe in each arm. Unexposed queries kept their original predictions. All exposed cases were eligible.

| Task and encoder | Original | Placebo | Same source removed | Placebo minus removal, points |
|---|---:|---:|---:|---:|
| [UrbanSound8K, YAMNet](results/matched/urbansound8K_yamnet.json) | 72.18% | 72.19% | 69.29% | **2.91** [2.14, 3.77] |
| [UrbanSound8K, VGGish](results/matched/urbansound8K_vggish.json) | 66.25% | 66.30% | 63.02% | **3.28** [2.45, 4.26] |
| [ESC-50, YAMNet](results/matched/esc50_yamnet.json) | 80.78% | 80.74% | 79.58% | **1.16** [0.76, 1.58] |
| [ESC-50, VGGish](results/matched/esc50_vggish.json) | 66.82% | 66.88% | 64.33% | **2.55** [1.94, 3.20] |

The second table weights clips equally over seeds 42, 0 and 1 and two paired draws. Brackets give 2.5th and 97.5th percentiles over resampled sources, conditional on fitted supports and draws. Different query sources may receive different refits. This diagnostic does not identify a causal fraction of the split difference. It uses the default iteration cap, which generated convergence warnings. See [the numerical checks](REPORT.md#numerical-checks).

## What the waveforms establish

| Seed 42, stock | Test clips | Same source | Same source and label | Exact active segment |
|---|---:|---:|---:|---:|
| UrbanSound8K | 8,732 | 1,184 | 1,153 | 86 |
| ESC-50 | 2,000 | 272 | 269 | 0 |

We required at least 100 ms of equal samples in all channels at a common native rate, with 32 frame changes within a 256-frame block. All 69 adjacent UrbanSound8K cases shared two seconds. Timestamps alone would have flagged 338 test clips. Only 76 of those had a qualifying run, and the scan found ten more. See [the pair ledger](results/wave/urbansound8K_stock.csv) and [the threshold sensitivity](docs/waveforms.md).

The supplied folds remove every same-source, same-label exposure in the tested runs. Some IDs still span folds under different labels, and different IDs can share audio. The [stricter local control](docs/protocols.md#can-the-supplied-queries-be-preserved-without-any-known-overlap) excludes all known linked sources while preserving test folds and class quotas.

## What reaches MAEB(v1)?

Neither focal classification task belongs to MAEB(v1). Ten of the eleven ordinary audio classification tasks in that benchmark use shuffled cross-validation. In the [separate scope audit](docs/scope.md), three GTZANGenre queries had identical full clips in support at seed 42. SIBFLEURS Urdu had one with a conflicting label. On GTZAN the [whole-clip intervention](docs/music.md) produced differences of only +0.023 and 0.000 points, with both intervals spanning zero. No leaderboard total or rank was recomputed.

## Upstream recommendation

Start with the [protocol discussion](drafts/issue.md). The [existing duplicate discussion](https://github.com/embeddings-benchmark/mteb/issues/3922) can take a [separate evidence note](drafts/duplicates.md). If maintainers want the change, review the [optional evaluator patch](upstream/01-predefined-folds.patch) and [two beta tasks](upstream/02-audio-tasks.patch) separately. Neither changes historical defaults. [Prior work and search limits](docs/clearance.md) explain the scope.

Run `sh scripts/reproduce.sh verify` for the audio-free integrity check. [Reproduction instructions](REPRODUCE.md) cover live evaluator replay, raw-data checks, fresh feature extraction and refits. Only manifests, hashes, code, predictions and derived results are included. Keep `.local/` private.

## License

The original audit code and documentation use the [MIT License](LICENSE). The draft patches for MTEB use [MTEB's Apache License 2.0](upstream/LICENSE). Third-party data and model weights retain their respective terms.
