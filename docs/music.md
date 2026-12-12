# Do exact GTZAN copies change the probe's accuracy?

The GTZANGenre task belongs to both live MAEB(v1) selections at the [audit revision](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/benchmarks/benchmarks/benchmarks.py#L3931-L4018). [The published statistics](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/descriptive_stats/AudioClassification/GTZANGenre.json) already indicate 986 unique audio items for 1,000 clips. We asked which of the repeated tracks a classifier actually trains on, and whether removing access to those tracks changes its predictions.

## The copies are real

We found [14 pairs with identical full waveforms](../results/scope/gtzan_audio.json) and three further pairs with exact active subsegments. Each of the 14 full pairs gave identical embedding vectors for both encoders. One full pair, rows 658 and 916, has conflicting genre labels. At seed 42, three held-out clips have whole-clip copies in the eight examples per label actually used for training. All three are label aligned.

| Fold | Selected support | Query |
|---:|---|---|
| 3 | metal.00045.wav | metal.00066.wav |
| 4 | metal.00061.wav | metal.00040.wav |
| 5 | hiphop.00078.wav | hiphop.00076.wav |

The corresponding counts for seeds 0 through 9 are 2, 1, 3, 4, 2, 2, 2, 1, 2 and 0. With seed 42 included, 22 of 11,000 query-seed observations have whole-clip matches. Three involve the conflicting pair. The observations reuse clips and fitted supports across seeds.

## The estimated effects are small

The [exploratory plan](extension-plan.md) compares whole-clip PCM matches with a wider definition from [Sturm's Table 2](https://arxiv.org/pdf/1306.1461#page=9). The latter uses published fingerprint matches confirmed by listening. Among those groups, exact equality is sufficient but unnecessary for a match in this sample. We keep the two definitions separate.

Each arm uses the original eight-shot label counts. For each exposed query group, two draws replace all matching supports, or replace the same number of other supports of those labels using identical donors. The same 100-iteration logistic regression is refit on each arm. Unexposed queries retain their original predictions. Values in the last two columns are placebo accuracy minus targeted accuracy in percentage points. The all-seed estimate includes seed 42 and 0 through 9. Brackets give conditional group-resampling percentiles.

| Encoder | Matching rule | Seed 42 | All 11 seeds |
|---|---|---:|---:|
| [YAMNet](../results/music/yamnet.json) | Whole-clip PCM | 0.000 | +0.023 [-0.036, +0.095] |
| VGGish | Whole-clip PCM | 0.000 | 0.000 [-0.036, +0.032] |
| YAMNet | Published fingerprint groups | +0.400 | +0.127 [-0.005, +0.332] |
| [VGGish](../results/music/vggish.json) | Published fingerprint groups | +0.250 | +0.064 [-0.014, +0.172] |

Stock accuracy through the actual evaluator at seed 42 was 79.9% for YAMNet and 78.9% for VGGish. On whole-clip replacements across all seeds and draws, placebo was correct and targeted wrong nine times for YAMNet, with four changes the other way. For VGGish, three gains and three losses canceled. All four conditional intervals span zero. These data identify repeated content and sensitivity under one intervention. They give little evidence for a substantial change in this task's overall score. No benchmark total, leaderboard entry or rank was recomputed.

The [script](../audit/music.py) uses the same pinned weights and native-rate mono decoding as the main study. For these longer clips it calls the wrappers' audio embedding methods directly, six clips per batch. The [checks](../audit/check_extensions.py) independently verify PCM grouping, exposure status, denominator, predictions and aggregates from the shared tables. See [the scope audit](scope.md) for recording identifiers, cross-label repeats and controls.
