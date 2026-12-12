# What changes when a query loses support from its own recording?

The [analysis plan](../PLAN.md) separates changing the folds from changing a
specific set of training clips. Here the query clips, their fold assignments,
their features and the eight-shot label counts stay fixed throughout.
The contrast measures how much the predictions of a frozen-feature probe
depend on access to clips from the query's recording.

## Results

Accuracies weight all held-out clips equally. The final two columns give
the placebo minus targeted contrast in percentage points, first over all
queries with a conditional source-resampling interval, then over eligible
queries alone. The 100-iteration logistic fit is the planned primary test.

| Dataset | Encoder | Probe | Original % | Placebo % | Targeted % | All clips, pp | Eligible, pp |
|---|---|---|---:|---:|---:|---:|---:|
| ESC-50 | [YAMNet](../results/matched/esc50_yamnet.json) | Logistic 100 | 80.78 | 80.74 | 79.58 | **1.16** [0.76, 1.58] | 8.60 |
| ESC-50 | YAMNet | Logistic 500 | 81.17 | 81.19 | 79.88 | 1.31 [0.89, 1.77] | 9.72 |
| ESC-50 | YAMNet | 1-NN | 65.78 | 65.77 | 64.16 | 1.61 [1.15, 2.11] | 12.11 |
| ESC-50 | [VGGish](../results/matched/esc50_vggish.json) | Logistic 100 | 66.82 | 66.88 | 64.33 | **2.55** [1.94, 3.20] | 18.94 |
| ESC-50 | VGGish | Logistic 500 | 66.90 | 66.95 | 64.41 | 2.54 [1.94, 3.18] | 18.87 |
| ESC-50 | VGGish | 1-NN | 53.50 | 53.53 | 49.67 | 3.87 [3.16, 4.62] | 29.03 |
| UrbanSound8K | [YAMNet](../results/matched/urbansound8K_yamnet.json) | Logistic 100 | 72.18 | 72.19 | 69.29 | **2.91** [2.14, 3.77] | 22.62 |
| UrbanSound8K | YAMNet | Logistic 500 | 72.18 | 72.19 | 69.29 | 2.91 [2.14, 3.77] | 22.62 |
| UrbanSound8K | YAMNet | 1-NN | 64.21 | 64.20 | 60.41 | 3.79 [3.10, 4.56] | 29.38 |
| UrbanSound8K | [VGGish](../results/matched/urbansound8K_vggish.json) | Logistic 100 | 66.25 | 66.30 | 63.02 | **3.28** [2.45, 4.26] | 25.54 |
| UrbanSound8K | VGGish | Logistic 500 | 66.25 | 66.30 | 63.02 | 3.28 [2.45, 4.26] | 25.54 |
| UrbanSound8K | VGGish | 1-NN | 57.03 | 57.03 | 52.75 | 4.28 [3.55, 5.14] | 33.14 |

Every exposed query was eligible on both tasks. One row in the counts
below is a clip paired with a split seed. The two replacement draws on
each logistic row are averaged.

* **ESC-50.** Logistic regression had 808 exposed rows out of 6,000 across
  three seeds, including six sharing only a differently labelled support.
  The 1-NN diagnostic had 2,929 of 22,000 across eleven seeds. The primary
  placebo changed accuracy by -0.04 points on YAMNet and +0.07 on VGGish.
  Weighting each source equally reduces the primary contrasts to 0.51 and
  1.14 points.
* **UrbanSound8K.** Logistic regression had 3,365 exposed rows out of 26,196.
  The 1-NN diagnostic had 12,400 of 96,052. The primary placebo changed
  accuracy by +0.01 points on YAMNet and +0.05 on VGGish. With equal source
  weights the primary contrasts shrink to 0.88 and 1.17 points. Among the
  57 exposed rows sharing only differently labelled supports the primary
  contrasts reverse direction (-1.75 and -3.51 points). Those differences
  amount to two and four extra correct targeted predictions across 114
  paired draws.

Convergence matters for interpretation. On ESC-50, 2,751 of 2,751 YAMNet
fits and 1,378 of 2,751 VGGish fits warned at 100 iterations. At 500
iterations, 1,706 YAMNet fits and zero VGGish fits warned. On UrbanSound8K
the corresponding warning counts were 1 and 134 out of 3,335 fits apiece.
At 500 iterations both counts fell to zero and every prediction was unchanged.
These counts include unchanged, placebo and targeted fits. The overall
primary contrast remained positive at each split seed in all four cases.

The [post hoc 2,500-iteration ESC-50 YAMNet check](../results/convergence/esc50_yamnet_matched.json)
repeated all three split seeds and both draws. No fit warned. The contrast
was **1.31 points** [0.89, 1.76], the same point estimate as at 500 iterations.

## Design

1. Reconstruct the five shuffled folds from the pinned row order. Repeat the
   stock sampler's reseeded shuffle of its previous index order, including
   the carried list length on UrbanSound8K. Require exact agreement with
   [the split manifests](../results/splits/) on every selected and held-out
   row in order. Fit the original classifier on the selected rows.
2. Group held-out clips by source within each fold. A source is the ESC-50
   `src_file` or UrbanSound8K `fsID`. For each exposed group, identify **all**
   selected rows from its source, including rows bearing a different label.
   The intervention uses training labels. Query labels enter the evaluation
   and descriptive breakdown only.
3. For each label among those rows, sample the same number of donor clips
   uniformly without replacement from unused training rows bearing that
   label and a different source from the query. Use the full complement
   of the held-out and original support sets. This includes any final row
   the carried index list could miss in a larger training pool. Other donors
   and other retained supports may share a source with one another.
4. The **targeted** arm replaces the query source's supports. The **placebo**
   arm keeps them and replaces the same number of different-source supports
   for each affected label, chosen uniformly without replacement. Both arms
   receive the same donor IDs in the vacated slots. Each arm retains eight
   distinct clips per label.
5. Refit each changed classifier and score only that fold's queries from the
   focal source. Every query in the group shares the same fits. A source in
   another fold gets its own fits. The two counterfactual prediction vectors
   therefore combine many fits. Neither represents one deployable classifier
   or a proposed evaluation split.

A group is eligible only when **every** affected label has enough donors and
placebo candidates. A shortage cancels both replacements for that group.
In the full result, infeasible and unexposed groups keep their original
predictions in both arms. The eligible result excludes both groups. The
largest possible absolute change in the full contrast from assigning arbitrary
paired outcomes to skipped exposed rows is their percentage of all rows.

## Estimation

The primary classifier is the unscaled scikit-learn `LogisticRegression`
with `max_iter=100` and `random_state` set to the split seed. The split seeds
are 42, 0 and 1, each with two replacement draws. Any convergence warning
for a dataset and encoder triggers a second complete analysis at 500
iterations. The original results remain in the output. The 1-nearest-neighbour
diagnostic uses squared Euclidean distance on the same features and resolves
ties by the first support position. It uses seeds 42 and 0 through 9 with
ten draws apiece.

Each group and draw uses NumPy `default_rng([20261212, seed, fold, source, draw])`.
Fold numbering starts at one, draw numbering at zero. Labels are processed
in ascending order, donors in row order and placebo candidates in support
order. This pairs the same interventions across encoders, iteration caps and
the common subset of nearest-neighbour draws. The original fit is constant
across draws.

The main contrast is **placebo accuracy minus targeted accuracy** in percentage
points. Every clip has equal weight, averaging over seeds and draws. This
differs slightly from averaging folds equally on UrbanSound8K, where fold
sizes differ by one. Both aggregates are available by seed. A positive
contrast means retaining the query's own source helped more than retaining
the sampled other supports of those labels. The placebo change relative to
the unchanged fit measures sensitivity to an ordinary matched swap.

The 5,000 resamples (NumPy seed 4729) keep each source's clips together
across all seeds and draws.
Each replicate samples as many sources with replacement as appear in the
reported stratum. Its contrast is the sum of those sources' paired differences
divided by their total number of query rows. The reported endpoints are the
2.5th and 97.5th percentiles. The JSON also includes the alternative mean
that weights each source equally. These are descriptive intervals conditional
on the fitted supports, sampled replacements and observed queries. They omit
retraining and split variability. Observations sharing support sets may be
dependent even across query sources.

The intervention changes which examples define a label. A shared recording
can carry distinctive context, repeated events, or shared audio samples.
This contrast cannot attribute the difference to any one mechanism. It
does not identify the effect of replacing the entire split protocol, encoder
pretraining exposure or a change to an aggregate benchmark score.

## Replay and files

With the checked shards, split manifests and local encoder outputs in place,
run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
nice -n 15 uv run --frozen --no-sync python -m audit.matched_run --workers 3
```

For one matrix, append e.g. `--task esc50 --encoder yamnet`. Add `--resume`
to reuse completed local seed checkpoints under `.local/matched/`. Omit
`--workers 3` for one worker. The runner checks the raw shard hashes, ordered
filename hash, model and dataset revisions, matrix file hash, dimensions,
dtype and finiteness before fitting.

For an offline check from the stored tables, run
`uv run --frozen --no-sync python -m audit.matched_verify`.
This checks exposure and feasibility from the split rows, compares the
original logistic predictions against the separate protocol analysis,
checks fit counts and recomputes the contrasts and intervals. Validating
the swapped predictions themselves and the warning totals requires refitting.

Each [result pair](../results/matched/) includes a JSON summary and a compressed
CSV with a row per method, split seed and zero-based clip ID. `hits` counts
selected support rows from the query's recording. `aligned` counts those
also matching its label. `original` is the stock prediction, while `placebo`
and `targeted` contain space-separated predictions in draw order. Flip
counts and paired correct-only counts use the row by seed by draw denominator.
They count repeated predictions on the same clips.

## Exploratory waveform breakdown

The [exploratory check](extension-plan.md) uses the complete UrbanSound8K
[waveform ledger](../results/wave/) to flag each query and seed with at
least one matching clip in its original support. A match requires exactly
equal decoded samples at an integer offset for at least 100 ms, including
a block of 256 frames with at least 32 changes. Multiple matching windows
or supports count once per query and seed. The code checks every seed
against the waveform protocol table and the seed 42 same-source query IDs
against the direct pair ledger.

The [breakdown](../results/matched_wave/urbansound8K.json) divides the
eligible rows by that flag, retaining the original paired outcomes. A clip
may fall into different strata at different seeds. Each stratum's contribution
is its paired contrast times its share of **all** query rows. Adding the two
contributions recovers the full contrast because unchanged rows contribute
zero. This is descriptive. All same-source supports are replaced together,
regardless of how many contain matching samples.

Of the 3,365 exposed rows in the logistic analysis, 228 had a verified
match (223 distinct clips from 138 sources). The remaining 3,137 had no
qualifying match. The paired difference per exposed row was larger in the
first group. The second group accounted for **most of the overall difference**
because it contained far more rows.

| Primary probe | Within verified match, pp | Within no qualifying match, pp | Contributions to all queries, pp |
|---|---:|---:|---:|
| YAMNet | 31.80 [24.60, 38.43] | 21.95 [17.00, 27.17] | 0.277 + 2.628 = 2.905 |
| VGGish | 30.48 [22.52, 38.01] | 25.18 [19.26, 31.86] | 0.265 + 3.016 = 3.281 |

Across the eleven 1-NN seeds there were 912 rows with a verified match.
Of those, 911 were eligible. One at seed 8 matched only a support carrying
a different source ID and had no same-source support. It retained its
original prediction in both arms. Shorter matches, low-variation sequences,
and matches altered by resampling could fall below the waveform criterion.

Run `uv run --frozen --no-sync python -m audit.matched_wave` after the waveform
analysis and the matched controls. Append `--check` to compare against the
stored breakdown without rewriting it.
