# feat: support predefined folds in classification cross-validation

Some classification datasets already assign each row to a fold. A task can now opt in by setting `fold_column_name` and `n_splits`. The column must contain integer IDs from 1 through `n_splits`, with every fold present.

The evaluator holds out each supplied fold once, encodes the input once and averages scores the same way as other classification tasks. The new path excludes fold IDs and labels from the encoder input. It rebuilds the sampling indices for each fold because training pools may shrink or grow. Reusing the first pool's indices can select an invalid position or make later rows unreachable.

Existing tasks keep their shuffled splits and sampler state. This change registers no tasks.

Tests in `test_undersampling.py` pin both the historical row order and an unequal-fold example with a shrinking pool, a growing pool and equal-sized pools. Invalid fold IDs are covered separately.
