# Which question does each comparison answer?

The target is the training set a classifier actually sees. In a single round let the query be a held-out clip and the support be the ordered examples supplied to the logistic regression. A query is exposed by source if at least one support clip has its source ID. A label-aligned exposure also requires equality of the two class labels. An exact signal exposure requires a verified active sample run with any training clip, regardless of IDs or labels. A query counts once for each relevant definition. See [the waveform criterion](waveforms.md).

## Five split definitions

| Manifest name | Partition | Support sampling |
|---|---|---|
| `stock` | Five shuffled row folds with the task seed | Carry training positions forward exactly as in the pinned evaluator |
| `reset5` | Same five shuffled folds | Start with all positions on each fold |
| `reset10` | Ten shuffled folds, UrbanSound8K only | Start with all positions on each fold |
| `supplied` | Hold out each provided fold in numeric order | Start with all positions on each fold |
| `group5` | Five folds from deterministic GroupKFold by source ID | Start with all positions on each fold |

Every round uses the first eight examples per label encountered in a shuffle of its training positions. The evaluator seeds a new NumPy RandomState with the same task seed for each shuffle. A fresh index list therefore does not imply independent random numbers between folds. GroupKFold and the supplied test partitions are fixed over seeds. Their supports vary. Shuffled partitions and supports both vary.

The [original sampler](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/abstasks/classification.py#L502-L560) reuses the shuffled list of local indices. On UrbanSound8K the first two training pools have 6,985 rows. The last three have 6,986. Position 6,985 is unreachable on those later folds. A larger first pool followed by a smaller pool can also yield an invalid index before all quotas fill. The historical path preserves the old behavior. The proposed opt-in path resets the list every time, including equal-sized pools.

[A deliberate failure test](../audit/carry.py) feeds the pinned sampler the supplied folds while retaining those old positions. It raises `IndexError` on all 11 seeds, in rounds 2 through 4. At seed 42 it fails in round 2 when 7,859 positions from round 1 are reused in a pool of 7,844. The historical five-fold run and a shuffled ten-fold run complete at every tested seed. The earlier discovery screen's ten-fold figure of 1,080 label-aligned queries used that carried permutation. We [reproduce it separately](../results/splits/carry.json). The matched ten-fold control here starts afresh on both sides and has 1,136 such queries at seed 42.

The main score is the unweighted mean of fold accuracies. The CSVs also permit pooling correct predictions over all queries. The two averages can differ when folds have unequal sizes. For each encoder and protocol, [the scorer](../audit/score.py) reports seed 42 separately and averages 0 through 9. Conditional source intervals concern **pooled** accuracy differences between protocols. We average each clip's paired accuracy differences over the ten seeds, resample entire source IDs with replacement 10,000 times (seed 681), divide by the number of sampled clips each time, and take percentiles 2.5 and 97.5. Each replicate keeps all clips from a sampled source together. This does not account for different fitted models, shared training rows across sources, or generalization to new datasets. The seed range is reported separately. We use no significance tests.

## Additional controls and departures from the plan

1. **Convergence.** The plan kept the default 100-iteration fit to match MTEB. Fits with a warning were rerun with a cap of 500. Because some fits still warned, [a post hoc extension](../audit/convergence.py) refit any remaining protocol cases at 2,500. Previously converged results remain in the aggregates. For the matched ESC-50 YAMNet control we first tested one draw at seed 42 and expanded the higher-cap check to all three planned seeds and both draws. That first draw is included once. The historical estimator is unchanged.
2. **Purging.** The original collections contain cross-label source IDs spanning supplied folds. [An exploratory control](../audit/purge.py) keeps each test fold unchanged, shuffles the training candidates in the original order, skips all candidates whose source is in the test fold, then fills the eight-shot quotas. Unaffected supports keep their relative order. The script reuses a supplied-fold prediction only when the ordered supports are identical. This is an analysis option outside the two proposed tasks. A source purge cannot rule out identical samples under unrelated IDs.
3. **Fixed-query interventions.** [The matched comparison](matched.md) holds a query and its training pool fixed, selects replacement IDs without using the query label, then refits both arms. Different query sources can use different models in the same fold. This is a local sensitivity estimate. It is not a usable benchmark score or an additive decomposition of the protocol difference.
4. **Scope.** The [extended checks](extension-plan.md) on GTZAN and on exact exposure strata were selected after the metadata screen. The [MAEB inventory](scope.md) describes the subset-specific evidence behind each flag.
5. **Threshold.** Exact equality alone can detect low-variation digital padding. The primary activity filter and a looser nonconstant sensitivity are both reported. Neither detects resampled, shifted by fractional frames, gain-adjusted, remixed or re-encoded material reliably.

The two datasets were selected after earlier exploration. The real-encoder evidence is a replication of the split behavior and a new assessment of sensitivity. The earlier features, standardization and apparent five-point change do not enter these scores.

## Can the supplied queries be preserved without any known overlap?

On UrbanSound8K we additionally joined source IDs whenever any of their clips shared a verified active run. The [connected components](../results/purge/urbansound8K_components.csv) reduce 1,297 identifiers to 1,290 groups. For each original test fold, we excluded all training clips in any represented group, then filled the original quotas from the same random ranking. This eliminates both source and detected waveform collisions by construction. It leaves every test clip in place and retains all eight examples per class. This post hoc diagnostic uses knowledge of the full unlabeled waveform collection. It cannot exclude undetected matches. The two upstream proposals use the fold column alone.

| UrbanSound8K, seeds 0 through 9 | YAMNet | VGGish |
|---|---:|---:|
| Supplied | 68.66% | 63.35% |
| [Skip held-out IDs](../results/purge/urbansound8K.json) | 68.80% | 63.47% |
| [Skip held-out connected components](../results/purge/urbansound8K_components.json) | 68.79% | 63.47% |

Across all 11 seeds, including seed 42, the first exclusion changes 13 of 110 support sets. The connected-component rule changes 18. Neither alters the seed 42 support. In ESC-50 the waveform graph adds no links. [Excluding held-out IDs](../results/purge/esc50.json) changes 19 of 55 support sets. The ten-seed averages move from 78.595% to 78.580% for YAMNet and from 62.030% to 62.005% for VGGish. All these scores use the default 100-iteration fit and the same fold weighting.
