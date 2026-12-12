# Should audio classification tasks be able to use supplied folds?

At [b3cba989](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/abstasks/classification.py#L357-L409), `ESC50` and `UrbanSound8k` use shuffled five-fold cross-validation. Both pinned datasets include a `fold` column. The [ESC-50 release](https://github.com/karolpiczak/ESC-50#dataset) supplies five folds and the [UrbanSound8K authors](https://urbansounddataset.weebly.com/urbansound8k.html) recommend ten.

At seed 42 I traced the eight examples per label actually used to fit each classifier. In ESC-50, 269 of 2,000 test clips shared a source and label with a selected training clip. In UrbanSound8K, 1,153 of 8,732 did. I found 86 UrbanSound8K test clips with at least 100 ms of exact active signal shared with a training clip. All 69 adjacent cases shared two seconds, including `72259-1-7-15.wav` and `72259-1-7-16.wav`.

The supplied folds remove the same-source, same-label matches in these two runs. They still have some cross-label sources and a few identical segments under different IDs. With equal fold counts and fresh sampling indices on both sides, shuffled accuracy exceeded supplied-fold accuracy by 1.92 to 3.69 percentage points across the four YAMNet and VGGish comparisons (means over seeds 0 through 9). Fold difficulty also changes.

With test clips fixed, replacing same-source training clips lowered accuracy relative to placebo by 2.91 / 3.28 pp on UrbanSound8K and 1.16 / 2.55 pp on ESC-50 (YAMNet / VGGish, means over seeds 42, 0, and 1). The placebo used the same replacements for other training clips matched by label and count, and its mean accuracy stayed within 0.07 pp of baseline.

The [audit repository](https://github.com/LongHuynh-vn/mteb-audio-audit) contains the reproducer scripts, fold manifests, and draft patches.

Would you be open to a task-level option for predefined fold IDs and separate beta versions of these two tasks? Existing tasks would keep their sampling and scores. The new versions would still sample eight clips per class. Simply swapping the splitter produces an `IndexError` on UrbanSound8K at seed 42 when fold two receives fold one's longer list of training indices.

Both classification tasks are outside the current MAEB(v1) selection. This is separate from the UrbanSound retrieval task and the duplicate dataset discussion in #3922.
