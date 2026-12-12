# Which MAEB tasks share audio or other identifiers?

The two environmental classification probes, `ESC50` and `UrbanSound8k`, are absent from [MAEB(v1) and its audio-only subset](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/benchmarks/benchmarks/benchmarks.py#L3931-L4018). The full benchmark includes [a distinct UrbanSound retrieval task](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/tasks/retrieval/zxx/urban_sound8k_retrieval.py#L41-L56). An exploratory follow-up checks **all 11 ordinary audio classification tasks** that do belong to both variants. These results establish selected support overlap. They do not measure leaderboard changes.

## Scope of the follow-up

At commit `b3cba989d99f334fc076b3153e46172607e10535`, the runtime registry returned 30 tasks in the full benchmark and 19 in audio-only. The full count includes `FSD2019Kaggle` with its curated subset. Pair, zero-shot and multilabel classification use other task types and are outside the 11. The [machine-readable inventory](../results/scope/maeb.json) records names by type, upstream task paths, dataset revisions, columns, file hashes, transforms, subset sizes and counts.

Ten of the 11 use [five-fold shuffled cross-validation](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/abstasks/classification.py#L332-L409). One uses separate train and test splits. Across these tasks the audit covers all 123 selected configurations. Metadata suffice for 122 and the remaining one requires the decoded audio check below. No explicit fold column appeared in the pinned Hub schemas we read. This does not rule out recommended partitions elsewhere. The routine asks for up to eight rows per label and [reshuffles the preceding index list](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/abstasks/classification.py#L502-L538) at each step. The audit reconstructs the splitter and calls that sampler directly, with seed 42 unless specified. It runs each language configuration separately. All overlap denominators count test rows, once per fit in the separate-split task. Multiple matching support clips count once for each test row.

[Upstream issue 3922](https://github.com/embeddings-benchmark/mteb/issues/3922) already raised potential duplicates. Five of the 11 have fewer unique audios than rows in [the published statistics](https://github.com/embeddings-benchmark/mteb/tree/b3cba989d99f334fc076b3153e46172607e10535/mteb/descriptive_stats/AudioClassification). The further question is whether a copy actually enters **the sampled support for the fold holding out its counterpart**. The checks below use public MTEB revisions. No credentials, original gated corpora or external speaker lookups are needed.

## Metadata screen

| Task | Test rows | Finding after support selection at seed 42 |
| --- | ---: | --- |
| BeijingOpera | 236 | Unique paths and leading file IDs. Published unique audio count 235. |
| BirdCLEF | 1,000 | Unique recording paths and URLs. Shared recordings across distinct uploads remain possible. |
| CREMA_D | 7,442 | 3,003 share an actor, 612 also share the emotion label. 300 share both actor and prompt, 18 also share the label. |
| CommonLanguageAgeDetection | 2,000 x 10 | No selected matches on client ID, path or sentence. Each repetition uses the same 2,000 test rows. |
| GTZANGenre | 1,000 | 428 share a nonempty artist field, 15 share artist and title. See the waveform comparison below. |
| IEMOCAPGender | 10,039 | 8,565 share a speaker proxy. 1,092 share a dialogue ID, of which 563 share the label. |
| MInDS14 | 6,951 | Unique paths within each of 12 selected language configurations. Local response numbers can recur across intents. |
| MridinghamTonic | 6,977 | Unique paths and leading file IDs. These fields cannot isolate instrument or session. |
| SIBFLEURS | 11,424 | 553 share a sentence, 552 also share its topic. One same-filename pair crosses with conflicting labels. |
| VoxCelebSA | 3,449 | 332 share a video ID proxy, 97 also share the label. 2,108 share a speaker ID proxy, 953 also share the label. |
| VoxPopuliLanguageID | 500 | All audio paths are null. The filter kept all rows. All full waveforms are distinct. |

Key qualifications follow.

- **Preprocessing.** The metadata replay runs the task methods for IEMOCAPGender, VoxCelebSA and CommonLanguageAgeDetection on their input fields. IEMOCAP maps Female and Male to 0 and 1. VoxCelebSA removes 104 disagreements from 3,553 rows, renames test to train and keeps the 23 `<mixed>` rows as a fourth label. CommonLanguage filters two age values and applies a 2,048-row test cap. The test set remains at 2,000 and two sparse training classes leave 53 selected supports per fit. [VoxPopuli's filter](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/tasks/classification/multilingual/vox_populi_language_id.py#L59-L83) requires at least 500 samples with no nonfinite values. Its [separate replay](../results/scope/voxpopuli.json) records 40 selected supports in every fold. It has no speaker or recording ID to test. The other seven tasks inherit the empty transform. MInDS14 omits en-AU and en-US even though the Hub lists both.
- **Identity.** [CREMA-D filenames](https://github.com/CheyneyComputerScience/CREMA-D/blob/master/docs/README.md) encode actor and sentence. For [IEMOCAP](https://sail.usc.edu/iemocap/iemocap_release.htm) we use the session plus the F or M in the final utterance token, checked against every gender field. This group encodes the label by construction. The dialogue key strips that final token. In [VoxCeleb](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/) we parse a speaker prefix, 11-character video key and five-digit utterance suffix, allowing underscores inside the video key. These proxies can link different speech events.
- **Prompts.** [SIB-FLEURS](https://huggingface.co/datasets/WueNLP/sib-fleurs/blob/main/README.md) can contain multiple readings of a sentence. Within each of the 102 configurations, `fleurs_id` and the literal sentence induce the same groups. An ID match alone says nothing about sample identity. There are 80 missing speaker IDs coded as -1, excluded from matching. In 25 configurations, one or more speaker IDs have multiple gender tags. Treat the ID counts in the JSON as field matches only.

## Distinguishing repeat definitions on GTZAN

The [MTEB task](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/tasks/classification/zxx/gtzan_genre.py) uses 1,000 clips from [this revision](https://huggingface.co/datasets/mteb/gtzan-genre/tree/53efa094d18619a4e2bf36123192ec7a01a7d1bf). The paths are unique. All 1,000 match [B. L. Sturm's index](https://github.com/boblsturm/GTZAN/blob/fedc781026cf1a20034830f8071c98d93a422016/index.txt). We verify the entire order and genre labels before assigning group IDs. The index asks users to cite B. L. Sturm, *The state of the art ten years after a state of the art: Future research in music information retrieval*, Journal of New Music Research 43(2), 147-172 (2014).

- The artist field and the artist-title pair are literal, whitespace-trimmed metadata keys. Missing fields are excluded from matches and retained in denominators. Seventeen rows lack an artist and eighteen lack one or both fields. Artist fields sometimes identify a composer. No alias resolution was attempted.
- [Sturm's Table 2](https://arxiv.org/pdf/1306.1461v2#page=9) calls similar fingerprints confirmed by listening “Exact.” The transcription in [scope_gtzan.py](../audit/scope_gtzan.py) uses verified row IDs. The fingerprint links alone produce 950 components including singletons. Adding the recording links produces 931 components, with transitive connections. We exclude the separate version column. At seed 42, 10 queries have a selected fingerprint match and 15 have a selected match under this broader recording definition.
- The [row manifest](../results/scope/gtzan_rows.csv) uses the lowest row number in each group as its identifier. A group can be a singleton. Only `pcm_group` requires a full decoded waveform match. [The split manifest](../results/scope/gtzan_splits.json) contains the actual ordered supports and held-out rows for all 11 seeds. A second sampler implementation verifies those sets and their order before the waveform scan.

The [decoded-sample census](../results/scope/gtzan_audio.json) finds **three full-track exposures among 1,000 test rows at seed 42**. All three have the same genre as their selected counterpart. The count falls from 15 with a matching artist and title, to 10 on published fingerprint links, to three with literal sample matches. For each of the 15 metadata pairs we also compared the held-out clip with the first selected same-genre support with a known, different artist and no shared recording group. None of those controls had a qualifying run. This checks specificity within these examples, without estimating a score effect.

| Fold | Test row | Support row | Identical frames at 22,050 Hz |
| ---: | ---: | ---: | ---: |
| 3 | 666 | 645 | 661,794 |
| 4 | 640 | 661 | 661,794 |
| 5 | 476 | 478 | 661,504 |

Over the entire corpus, 14 full-track pairs leave 986 distinct waveforms, consistent with [the upstream count](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/descriptive_stats/AudioClassification/GTZANGenre.json#L1-L14). The [checksums](../results/scope/gtzan_pcm.csv) cover the original little-endian 16-bit mono samples and the normalized little-endian float64 samples separately. Reading the integer frames with Python's `wave` module agrees exactly with libsndfile's float64 output multiplied by 32,768 on every row.

A second search considers arbitrary integer sample offsets for all 499,500 unordered pairs via the shared [waveform index](../audit/wave_search.py). A run must last at least 100 ms and contain a 256-frame block with at least 32 frame-to-frame changes. The index proposed 17 pairs. Sample comparisons confirmed the 14 full pairs and three more with partial runs. Rows 715/722 share 660,640 frames, 747/780 share 659,776 and 873/874 share two runs of 213,683 and 445,939 frames. All 17 pairs belong to Sturm fingerprint groups. Shorter, inactive, distorted, or nonidentically decoded matches may go undetected.

None of those extra three pairs entered opposing roles at seed 42. For seeds 0 through 9, the numbers of test rows exposed to an exact **full** support copy were 2, 1, 3, 4, 2, 2, 2, 1, 2, 0. Counting qualifying partial matches as well gives 2, 1, 3, 4, 3, 2, 3, 3, 3, 0. The single cross-label pair, rows 658 and 916, crossed once at seed 0 and in both directions at seed 5. Repeated seeds reuse the same data.

## Full-clip checks beyond GTZAN

The [repeat report](../results/scope/repeats.json) checks entire decoded clips on the other four flagged tasks. For SIBFLEURS it covers only the Urdu subset where the metadata screen found the filename collision. A separate [VoxPopuli check](../results/scope/voxpopuli.json) closes the one sampling case requiring waveform validation. Other than GTZAN, these comparisons do not search for shorter matches inside unequal clips.

| Task or subset | Rows | Unique waveforms | Full pairs | Test rows sharing a selected copy, seed 42 | Same count by seed 0 through 9 |
| --- | ---: | ---: | ---: | ---: | --- |
| BeijingOpera | 236 | 235 | 1 | 0 | 1, 0, 0, 0, 0, 0, 0, 0, 0, 1 |
| CREMA_D | 7,442 | 7,439 | 3 | 0 | 0 in all ten |
| SIBFLEURS urd_Arab | 112 | 111 | 1 | 1 | 1, 1, 2, 1, 2, 2, 1, 2, 2, 2 |
| VoxCelebSA | 3,449 | 3,448 | 1 | 0 | 0 in all ten |
| VoxPopuliLanguageID | 500 | 500 | 0 | 0 | 0 in all ten |

**One contradictory example.** [The Urdu split](https://huggingface.co/datasets/mteb/sib-fleurs-multilingual-mini/tree/186b61175fbd77059f769b6bf1110d449a2ff311/urd_Arab) has 111 [published unique audios](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/descriptive_stats/AudioClassification/SIBFLEURS.json#L4280-L4295) among 112 rows. In fold 2 at seed 42, row 90 is held out with category 5 while row 97 enters training with category 6. Their encoded bytes agree and all 180,480 mono frames at 16 kHz match exactly. A conflicting label can mislead a classifier. We do not infer a direction of score change.

The three CREMA_D pairs also have conflicting labels and byte-identical input files. None appears in selected opposing roles at any tested seed. The VoxCelebSA pair has the same label and matching file bytes. It also never crosses the sampled split at these seeds. BeijingOpera rows 88 and 89 have different file bytes but identical samples and labels. These examples illustrate why the audit distinguishes file bytes, decoded samples, label agreement and post-sampling exposure.

For each of the five checks in this table, the script verifies full-file SHA-256 values and compares labels and identifying columns against the metadata projection in original order. After the transform it traces the pinned evaluator at all 11 seeds with row IDs in place of embeddings. It checks ordered support and test IDs, including the actual embedding indices, on each fold. These 275 fold checks stop before classifier fitting. The report's `raw_rows` indices precede filtering, while its split and pair indices reference the transformed rows.

## Reproduction

From the repository root, after preparing the pinned upstream checkout and locked environment, run the following in sequence.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 uv run --no-sync python -m audit.scope
nice -n 15 uv run --no-sync python -m audit.scope_gtzan
nice -n 15 uv run --no-sync python -m audit.scope_repeats
nice -n 15 uv run --no-sync python -m pytest -q tests/test_scope.py
```

The first command after the export reads public revision metadata, the GTZAN index and exact Parquet footer and column ranges. The 131 projected shards account for 1,366 ranges and 4,758,398 payload bytes before caching. The manifest includes the Hub's full-file SHA-256 and a SHA-256 of ordered `[start, end_exclusive, range_sha256]` triples encoded as compact JSON. This stage verifies responses and projected row counts. It cannot verify unread parts of those files.

The next two commands download the selected full shards into the ignored `.local/scope/` directory and verify their complete SHA-256 values. They require about 2.69 GB of downloads plus temporary working space. The tests use local artifacts. Row IDs start at zero, fold numbers at one. Exact matches refer to original-rate decoded samples across all channels. Hashes nominate full-track matches and each positive pair is checked sample by sample. Speech results record only row numbers, labels and comparison measurements. No audio is included.

The portable VoxPopuli check runs the upstream filter on original-rate mono float32 arrays decoded with libsndfile. As an independent check, we repeated the row filter with the dataset's own audio feature and TorchCodec, using FFmpeg 9.0.2. The retained row IDs and recorded split digests agreed. Both paths use the same libsndfile waveform comparison. To repeat the optional decoder check with the [local FFmpeg setup](encoders.md#optional-decoder-checks), use the following command.

```sh
nice -n 15 uv run --frozen --no-sync env DYLD_LIBRARY_PATH="$PWD/.local/features/decoder_av/av/.dylibs" python -m audit.scope_repeats --check-voxpopuli-decoder
```
