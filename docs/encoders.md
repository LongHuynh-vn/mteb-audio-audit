# Frozen audio features

The two probes reuse one matrix per model and task. Each row represents one complete clip. The model sees only the waveform and native sampling rate. Filename, label, fold, source ID and timestamps never enter the encoder. No centering, scaling or normalization is applied to the output vectors.

## Rebuild

Use the repository's pinned checkout, locked environment and verified shards. Run from the repository root.

```sh
nice -n 15 env OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 uv run --frozen --no-sync python -m audit.encode
```

Use `--task esc50` or `--task urbansound8K` for one dataset, and `--model yamnet` or `--model vggish` for one representation. If a separate fetch is still running, `--wait-seconds 1500` allows up to 1,500 seconds per missing shard. Waiting is off by default.

The command verifies the MTEB revision and checks for tracked source edits. It obtains the PyTorch checkpoint files on first use and verifies their SHA-256 digests before loading. The checkpoint URLs and digests are recorded in [the encoder manifests](../results/encoders/). Inference uses CPU, evaluation mode and three PyTorch intra-op threads. Each clip is processed independently.

The script reads 16 rows per Arrow batch in the order of [shards.tsv](../shards.tsv). It checks each shard's byte length and digest and compares streamed clip names to a separate projection of the filename column. A nonempty audio path must agree with the clip name. Row order is fingerprinted as SHA-256 over UTF-8 filenames, each followed by a line feed, including the last. Duplicate names, unexpected dimensions, incorrect output types and non-finite results stop the run.

Only the manifests go in version control. Float32 matrices, weights and per-shard checkpoints stay under `.local/features/`. Rerunning the same command validates the checkpoint provenance, shapes and file hashes before reuse. A change to the extractor, input, model or recorded runtime versions invalidates the affected cache. CPU kernels and numerical libraries can vary by platform. The recorded matrix hashes identify the actual runs.

## Signal processing

The extraction path uses the registry at [MTEB b3cba989](https://github.com/embeddings-benchmark/mteb/tree/b3cba989d99f334fc076b3153e46172607e10535). It calls `mteb.get_model` with revision `1` and uses MTEB's `create_dataloader` and each wrapper's `encode`. Both models use the PyTorch port in `torch-vggish-yamnet==0.2.1`. No equivalence to a TensorFlow build is assumed.

The loader checks the concrete wrappers' `model.training`, `embed_dim` and `sampling_rate` at runtime. MTEB's general registry return type omits these attributes, so an optional `ty check --extra-search-path .local/upstream audit/encode.py` reports three missing attributes at that guard.

The local loader decodes the WAV bytes with SoundFile and libsndfile as float32 and averages channels at the native rate. This replaces the usual Hugging Face Datasets audio decoder and lets extraction run without a system FFmpeg installation. Both wrappers resample to 16 kHz with TorchAudio, divide by the absolute peak only if it exceeds one, and use no duration cap. The common spectral front end uses a 25 ms periodic Hann window, 10 ms hop, 512-point real FFT and 64 mel bands from 125 to 7,500 Hz.

| Wrapper | Input to the network | Returned vector |
|---|---|---|
| [google/yamnet](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/models/model_implementations/yamnet_models.py) | Right-pad to 15,600 samples plus an integer multiple of 7,680. Use float32 log-mel with offset 0.001 and 96-frame patches every 48 frames. | Mean of the 1,024-dimensional patch embeddings. Classifier logits are discarded. |
| [google/vggish](https://github.com/embeddings-benchmark/mteb/blob/b3cba989d99f334fc076b3153e46172607e10535/mteb/models/model_implementations/vggish_models.py) | Right-pad only clips shorter than 15,600 samples. Compute log-mel in float64 with offset 0.01, cast to float32 and take complete non-overlapping 96-frame patches. | Mean of the 128-dimensional patch embeddings. The wrapper removes the final ReLU. |

These are frozen representations for the paired protocol comparisons. They share an audio pretraining family. The split audit does not establish whether pretraining included any of the recordings.

## Optional decoder checks

The [comparison script](../audit/check_decoder.py) uses `datasets.Audio()` with TorchCodec in two separate checks.

* With `--all-waveforms`, it streams every clip through both decoders and compares the resulting mono arrays at the native sample rate. It checks shape, rate, dtype and finite values and counts any clips excluded from sample comparisons by reason. This check stops before resampling or running a model.
* With no flag, it independently loads rows `0`, `n // 2` and `n - 1` from each shard of length `n`. It compares native sample rates, mono samples and the two wrappers' fresh outputs against the corresponding saved rows. These fixed positions check all shard boundaries. They do not cover every clip.

Both checks report counts of unequal scalars and maximum absolute differences, using exact numerical comparison without a tolerance. This tests the signals consumed by the wrappers after channel averaging. The separate overlap analysis examines the original channels.

After `audit.score` finishes, the post hoc `--sensitivity` step reads the full comparison and uses the Datasets decoder to re-encode every clip with different waveform values. Clips with identical inputs retain their original embeddings. If any row was incomparable, the script stops before fitting. It refits all five UrbanSound8K protocols with each matrix for seed 42 and seeds 0 through 9. For every query it checks the original prediction and any retry against the saved baseline, including the seed, protocol, fold and row ID. In each pair of numbers, the first is for the 100-iteration fit and the second includes retries of warning fits at 500 iterations. The comparison leaves the primary matrices and scores unchanged.

### Results

The fixed-position check matched every waveform and every output vector for [six ESC-50 clips](../results/encoders/decoder_esc50.json) and [48 UrbanSound8K clips](../results/encoders/decoder_urbansound8K.json). The full comparison found eight exceptions outside that sample. All clips were comparable, with matching rates, shapes and float32 output types.

| Dataset | Comparable clips | Clips with differences | Unequal mono samples | Maximum absolute difference |
|---|---:|---:|---:|---:|
| [ESC-50](../results/encoders/decoder_full_esc50.json) | 2,000 | 0 | 0 / 441,000,000 | 0 |
| [UrbanSound8K](../results/encoders/decoder_full_urbansound8K.json) | 8,732 | 8 | 210,802 / 1,518,176,252 | 0.0062561 |

All eight exceptions used Microsoft ADPCM. Seven came from recording 36429, and one from recording 88466. The IMA ADPCM clip from recording 19007 matched exactly. Re-encoding the eight exceptions changed all eight vectors for each model.

The [probe comparison](../results/encoders/sensitivity_urbansound8K.json) verified 480,260 baseline predictions per model at each iteration budget. These counts include the same clips across 11 seeds and five protocols. Changing decoder altered 34 YAMNet and 53 VGGish predictions at 100 iterations, then 34 and 40 after retries. The largest absolute change in mean fold accuracy for a single model, seed and protocol was 0.02291 percentage points. Averaging over seeds 0 through 9, the largest absolute change was 0.00459 percentage points or less. This check covers the five protocol scores. The matched replacement analyses use the original matrices.

### Commands

With compatible FFmpeg shared libraries already available, run `nice -n 15 uv run --frozen --no-sync python -m audit.check_decoder`. The macOS arm64 run used the FFmpeg libraries from a separate PyAV wheel. The following commands keep those files under the ignored feature directory and limit the library path override to this one command.

```sh
nice -n 15 uv pip install --python .venv/bin/python --target .local/features/decoder_av --no-deps --only-binary=:all: av==19.0.2
lib="$PWD/.local/features/decoder_av/av/.dylibs"
for file in "$lib"/lib*.1.102.dylib
do
    link="${file%.1.102.dylib}.dylib"
    [ -e "$link" ] || ln -s "${file##*/}" "$link"
done
nice -n 15 uv run --frozen --no-sync env DYLD_LIBRARY_PATH="$lib" python -m audit.check_decoder
nice -n 15 uv run --frozen --no-sync env DYLD_LIBRARY_PATH="$lib" python -m audit.check_decoder --all-waveforms
nice -n 15 uv run --frozen --no-sync env DYLD_LIBRARY_PATH="$lib" python -m audit.check_decoder --task urbansound8K --sensitivity
```
