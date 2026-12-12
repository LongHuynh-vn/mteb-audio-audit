# Exploratory checks

The task inventory led to GTZANGenre. The analysis below was added after observing artist and title and published repeat groups in seed 42 supports, before measuring their neural probe effects. It is separate from the two planned protocol comparisons.

* Reuse the two feature extractors on all 1,000 clips, in verified shard order. Check actual MTEB seed 42 scores against an independent reconstruction.
* Use the published fingerprint repeat groups in Table 2 of [Sturm](https://arxiv.org/pdf/1306.1461#page=9) as a fixed definition. Separately test whole-clip PCM identity if present. A published fingerprint match does not require byte identity. Do not equate an artist or a title with an identical recording.
* On stock seed 42 and seeds 0 through 9, use two paired same-label replacement draws and the unscaled logistic probe. Preserve all clips in the denominator, keep unmatched queries unchanged and summarize exposure separately. Repeat at 500 iterations if needed. No claim about rank or the other benchmark tasks.
* As a separate diagnostic, stratify the planned UrbanSound8K replacement analysis by whether a selected support contains an exact active segment from the test clip. This still removes all supports tied to the source. It cannot separate identical samples from other shared characteristics.
