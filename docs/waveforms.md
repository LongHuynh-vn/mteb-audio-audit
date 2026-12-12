# Exact waveform overlap

**86 of 8,732 UrbanSound8K test clips (0.985%) share at least 100 ms of
exact, active audio with a selected training clip at seed 42.** These
86 queries span 54 source IDs. In 84 cases the support also has the same
label. The corresponding count on ESC-50 is 0 of 2,000. The activity
criterion requires 32 frame changes within one 256-frame block of the
match, for the reasons below. The [full summary](../results/wave/summary.json)
and [stock comparison table](../results/wave/urbansound8K_stock.csv)
separate source, metadata and sample evidence.

## What survives eight-shot sampling

| UrbanSound8K, stock seed 42 | Directed pairs | Distinct test clips |
|---|---:|---:|
| Same Freesound ID | 1,371 | 1,184 |
| Same ID and label | 1,326 | 1,153 |
| Same ID with overlapping metadata intervals | 349 | 338 |
| Active exact match, any lag, at least 0.1 s | 86 | 86 |
| At least 1 s | 75 | 75 |
| At least 2 s | 74 | 74 |
| Adjacent slices with an exact 2 s match at the expected hop | 69 | 69 |

All 1,371 same-ID pairs were eligible for the native-rate comparison.
Among the 349 nominal overlaps, the longest equality at the predicted lag
was **three frames**. Only one pair had an active match within 50 ms of
that lag. Searching all lags confirmed a match for 76 of the 338 flagged
queries and found another ten queries outside that set. The 69 adjacent
pairs matched exactly at the two-second hop. Shifting that alignment by
one frame each way reduced the longest contiguous equality to at most
two frames. The 17 nonadjacent hits concentrate on three sources, with
11 from 177726, four from 113202 and two from 180937. This concentration
matters for both thresholds and uncertainty.

There were no active matches among 277,338 eligible different-ID stock
pairs, including 28,017 same-label controls. The other 419,851 of 697,189
different-ID pairs were ineligible. This zero is specific to the selected
support sets. [Lowering the activity threshold to a single frame
change](../results/wave/urbansound8K_sensitivity.json) still gives exactly
86 UrbanSound8K test clips at seed 42. Corpus-wide it adds 13 pairs and
86 runs, each extra run containing just one to three changes.

## Beyond the sampled split

Of 38,119,546 distinct UrbanSound8K pairs, 15,229,408 shared a native
sample rate and channel count and met the length requirement. Six clips
are shorter than 100 ms. The [full scan](../results/wave/urbansound8K_runs.csv)
found 4,945 qualifying pairs. The separate WAV byte comparison confirmed
all 10,272 maximal runs. Several runs can come from the same pair.

* **Adjacent slices.** All 4,040 start differences are 0.5 s in the
  metadata. In 4,037 pairs the exact two-second match occurs at a
  two-second hop. The [three exceptions](../results/wave/urbansound8K_adjacent_exceptions.csv)
  are MS ADPCM clips from 36429. They have cosine similarity 0.99937 to
  0.99978 at the two-second hop, yet their longest exact runs there are
  only 235 to 428 frames.
* **Across supplied folds.** Five IDs yield [1,561 cross-fold
  pairs](../results/wave/urbansound8K_supplied_crossings.csv) before
  support sampling. All carry different labels. Four IDs produce 53
  active exact pairs spanning folds. Another 11 active pairs cross both
  fold and source ID, all with the same label. For example, siren clips
  `43805-8-0-0.wav` and `43806-8-0-0.wav` share 189,120 stereo frames
  at 48 kHz, or 3.94 s. Across the corpus, these 11 are the only
  different-ID pairs that qualify.
* **After sampling.** [The supplied protocol](../results/wave/protocols.csv)
  exposes zero UrbanSound8K queries at seed 42 and 11 query-seed cases
  across seeds 0 through 9, all with different labels. The source-grouped
  protocol exposes zero at seed 42 and three across seeds 0 through 9,
  all on different IDs. These totals count repeated evaluations of the
  same 8,732 clips. Source grouping cannot screen out audio shared across
  identifiers.

## Two ways that timestamps mislead

* **A cross-label example.** The seed-42 stock support
  `180937-4-1-20.wav` (drilling, supplied fold 9) and held-out
  `180937-7-3-19.wav` (jackhammer, supplied fold 1) have nominal starts
  of 313.481213 s and 314.084561 s. The second start is 0.603348 s later
  on paper. In the actual stereo 96 kHz files, the first 297,922 frames
  of the support equal the last 297,922 frames of the query. This gives
  3.103354 s of exact overlap at a lag of **negative** 86,078 frames.
  The same support shares 105,922 frames with `180937-7-3-18.wav`.
  This is a risk for splits based on the supplied folds too. Whether a
  specific run selects either side is a separate question.
* **Repeating audio.** For `113202-5-0-26.wav` paired with
  `113202-5-0-23.wav` (engine idling), five exact lags are spaced
  144,150 frames apart. Counting matches instead of queries would give
  this pair disproportionate weight. The signal can recur even when the
  corresponding extraction intervals would have been disjoint.

## ESC-50 and the activity threshold

No active match was found among the 1,999,000 distinct ESC-50 pairs,
including [five same-ID pairs across the supplied folds](../results/wave/esc50_supplied_crossings.csv)
and [323 directed same-ID stock pairs](../results/wave/esc50_stock.csv)
covering 272 queries. Simply requiring the waveform to be nonconstant
gives a very different result. At the same 100 ms minimum duration there
are [50,096 maximal nonconstant runs in 42,806 pairs](../results/wave/esc50_sensitivity.json).
Every one changes between frames just one to eight times across the entire
run. On the stock split, 408 queries have a match by that loose definition.
Only five have one from the same source. Sparse matches like these are
poor evidence for shared recorded content.

The [cross-corpus check](../results/wave/cross_sensitivity.json) finds 94
Freesound IDs in both datasets, covering 106 ESC-50 clips and 474 UrbanSound8K
clips. Only 34 of the 616 same-ID cross-corpus pairs pass the native-grid
and length filters. Across all IDs, 794,000 of 17,464,000 cross-corpus
pairs qualify for comparison and none match the active criterion. The two
source inventories overlap despite the absence of exact matches in that
restricted comparison.

## What the counts mean

A stock pair is directed. Clip `a` is one of the eight selected training clips
per label, and `b` is held out in the same round. Each test row is counted once
per protocol and seed even when several supports match. A corpus pair is an
unordered pair of distinct rows. It can have multiple matching runs, including
at different lags. A pre-existing repeated pattern can yield the same PCM
without establishing that two intervals occupy the same wall-clock time in the
original recording.

The [pinned evaluator](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/abstasks/classification.py#L357-L409)
uses the [carried sampling order](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/abstasks/classification.py#L518-L560).
[The waveform replay](../audit/wave.py) independently partitions the seed-42
permutation into five chunks and composes the permutation of training positions
across rounds. [The manifest check](../audit/wave_protocols.py) compares the
full ordered stock support and test lists, then intersects the exact pairs
with each saved split. A supplied-fold crossing in the full corpus is only a
potential exposure until one endpoint is actually selected.

## Provenance and timing

The [dataset authors](https://urbansounddataset.weebly.com/urbansound8k.html)
identify the original Freesound recording with `fsID` and give times in that
recording. Adjacency here means consecutive slice indices within one
`fsID-classID-occurrenceID` prefix. The
[paper, page 3](https://www.justinsalamon.com/uploads/4/3/9/4/4394963/salamon_urbansound_acmmm14.pdf#page=3)
describes four-second windows with a two-second step.

[The provenance check](../audit/wave_provenance.py) reads the authors'
`metadata/UrbanSound8K.csv` from the
[Zenodo release](https://zenodo.org/records/1203745). To avoid fetching the
entire 6 GB archive it reads a pinned one-million-byte suffix. It resumes at
one byte-aligned DEFLATE block, discards the early output and accepts only
the exact CSV SHA-256 recorded in the script. Its MD5 also agrees with
[Salamon's separate soundata index](https://zenodo.org/records/11176928).
An unmodified CSV from the full archive can instead be placed at
`.local/wave/UrbanSound8K.csv`. The two soundata manifests
([UrbanSound8K](https://zenodo.org/records/11176928),
[ESC-50](https://zenodo.org/records/11176809)) provide per-filename WAV
checksums. MD5 here checks consistency with the inventories. The corpus
scan separately checks each input shard's SHA-256 against [the pinned
digests](../shards.tsv).

[All 10,732 WAV checksums agree](../results/wave/provenance.json).
The UrbanSound8K CSV and pinned shards agree in row order, all six
non-time columns and timestamps rounded to microseconds. Parsing the CSV
as float64 produced tiny differences for 101 starts and 150 ends, at
most 2.85e-14 s. The half-second step is already present in the release.
Its discrepancy with the measured hop predates these task shards.

For lag `d` compare frame `a[t + d]` with `b[t]` wherever both exist.
The nominal lag is the difference of the two start times, second minus
first, rounded to the nearest native frame. The interval flag requires
more than one microsecond of intersection. The near-time check asks whether
any qualifying exact run occurs within 50 ms of that predicted lag. The
exploratory adjusted lag replaces each start by
`start + 1.5 * slice_index` before differencing, testing whether a two-second
step from a fixed occurrence start explains the data. This diagnostic
cannot recover absolute timing or establish the implementation that produced
the original CSV. It agrees within one frame for 4,090 matching pairs,
including the 4,037 adjacent cases and 53 cross-label pairs.

## How the search covers every integer lag

1. Decode WAV bytes at native sample rate with libsndfile. Keep the original
   channel order, represent normalized samples in float64, reject nonfinite
   samples and canonicalize signed zero. An eligible pair has the same
   sample rate and channel count and at least 100 ms of audio in each clip.
   One frame consists of all channels at one instant.
2. Require an exact contiguous match of at least `ceil(rate / 10)` frames.
   At least one 256-frame block in the match must contain 32 changes or more
   between consecutive frame vectors. This operational definition of
   **active** excludes constant runs and many padding boundaries. It allows
   quiet, periodic or artificial signals. It does not test audibility.
3. [Index](../audit/wave_search.py) the leftmost minimum-ranked active
   block in every sliding 100 ms window containing one. Rank depends solely
   on the block's samples. Every qualifying run contains a whole such window
   around at least one active block. The two identical windows necessarily
   choose the same relative block position, including ties. Their block
   digests therefore nominate that pair and exact lag. No stride, timestamp,
   label or source-ID filter enters this search.
4. Compare the full aligned span at every candidate lag. Split the exact
   all-channel equality mask into maximal contiguous runs and apply the
   length and activity criteria to each. Even a digest collision can only
   generate extra work. For primary within-corpus matches of identical
   uncompressed WAV subtype, Python's separate `wave` reader also checks
   the actual PCM interval bytes.
5. Explicitly retest the metadata offsets of same-source stock pairs and the
   two-second offset of every adjacent pair even if absent from the index.
   The offset shifted by one frame in either direction and different-source
   supports of the same label serve as negative controls. The secondary
   search lowers the activity threshold to one change. It covers every
   nonconstant exact run of the stated minimum length within each corpus.
   For adjacent exceptions only, `exception_cosine` gives the cosine of
   up to the first two overlapping seconds at the predicted two-second hop,
   flattening channels. This exploratory similarity check never qualifies
   a pair as exact.

These are descriptive checks. A negative result leaves shorter, gain-adjusted,
resampled, channel-remixed, compressed or otherwise transformed relationships
open. Exact matches alone say nothing about the direction of a score change.

## Replay and files

From the project root after setup, shard verification and split generation,
run the following commands. Only the provenance step needs network access
for reference files on a fresh cache.

```sh
nice -n 15 uv run --no-sync python -m audit.wave
nice -n 15 uv run --no-sync python -m audit.wave_protocols
nice -n 15 uv run --no-sync python -m audit.wave_provenance
nice -n 15 uv run --no-sync python -m audit.wave_sensitivity
nice -n 15 uv run --no-sync python -m pytest -q tests/test_wave.py
```

For an offline count check using just the saved tables, run
`uv run --no-sync python -m audit.wave_protocols --check`. This checks the
run table against row metadata and recomputes query counts. Verifying the
samples themselves requires the pinned Parquet shards.

In [the results directory](../results/wave), row IDs and frame starts are
zero-based. Folds are one-based. The `*_runs.csv` tables record each maximal
active run with both start frames, length and lag. The `*_stock.csv` tables
include **all** directed seed-42 same-ID pairs, including negatives.
`*_supplied_crossings.csv` lists all unordered same-ID pairs crossing the
published folds before support sampling. `*_span`, `*_equal` and `*_longest`
mean the number of comparable frames, total equal frames and longest
contiguous equal run at that specific lag, before the activity filter.
`best_frames` is the longest qualifying run over all lags. Blank fields are
inapplicable. [Protocol counts](../results/wave/protocols.csv) use all
matching pairs regardless of ID. No recording or embedding is distributed.
