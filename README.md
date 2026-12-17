<p align="center">
  <img src="assets/applio_mascot.png" alt="Applio mascot" width="180">
</p>

# redpanda-vc

A fork of [Applio](https://github.com/IAHispano/Applio) for training RVC voice models and running batch and realtime voice conversion.

## Realtime

- **Desktop GUI:** launch with `run-realtime-gui.bat`.
- **WebUI:** supports multiple GPUs via isolated workers (`Automatic` assigns each stream to an available GPU) and uses binary WebSockets (including with `--share`, with HTTP fallback).

## Training from scratch

New HiFi-GAN generators start with a trainable NSF source gain of `-0.8` to keep the pitch signal strong at initialization. Pretrained and resumed generators keep their saved gain, even when you reset the optimizer.

## Multi-GPU training

- Set **GPU Number** under **Training → Advanced Settings** (e.g. `0-1`). Batch size and duration limits apply **per GPU**.
- Optional multi-GPU and Linux CUDA tuning settings are under **Training → Advanced Settings** (gradient accumulation, DDP gradient precision, `torch.compile`, CUDA Graphs, frame padding, cuDNN autotuning, TF32, DDP bucket autotuning, and NCCL diagnostics).
- Run `python rvc/train/train.py --help` for all CLI flags, or pass `--benchmark` to measure throughput without writing checkpoints.

## TPU extraction

After preprocessing, use `tpu` or `tpu:0` in the WebUI. RMVPE groups CPU BiGRU inputs by their original padded length. The CPU compute thread count for TPU extraction defaults to the smaller of the requested CPU count and 8. Set `RVC_TPU_EXTRACT_THREADS` to change that ceiling. The audio loader and output writers use separate pools.

To benchmark a preprocessed model on a Colab TPU VM, replace `MODEL_NAME` with its folder name under `logs/` and run this from the repository root.

```bash
env/bin/python -u scripts/benchmark_tpu_extraction.py --model MODEL_NAME --count 1000 --install-tcmalloc
```

The optional `--install-tcmalloc` flag installs gperftools and its allocator on Debian or Ubuntu if the library is missing, and checks that the worker loaded it. It requires root for package installation. The WebUI and CLI automatically preload an installed TCMalloc library for TPU children on Linux unless another allocator is preloaded or `RVC_TPU_TCMALLOC=0` is set.

The benchmark samples existing slices without replacing training files. It validates the saved arrays and removes its temporary outputs and compilation cache on exit. Stage timings include host work and transfers. The time projection excludes the first chunk, and the space projection excludes filesystem overhead.

### Comparing pitch extraction modes

Add `--compare` to the benchmark command to run three passes on the same sampled clips. The worker uses the requested thread ceiling for all three. Each pass writes its own temporary files. The comparison rejects any change to the voiced mask, coarse pitch bins, feature values, shapes or data types, and any continuous pitch difference above 0.01 Hz. The comparison uses standard mode as its reference and suggests an alternative only if throughput after the first chunk improves by at least 5%. Verify the result on your own TPU before using a new mode for a full run.

TPU RMVPE extraction uses compact mode by default. Set `RVC_TPU_PITCH_MODE` before launching the WebUI or CLI to override it.

- `standard` runs RMVPE and its CPU pitch head sequentially.
- `overlap` runs one CPU pitch head batch while the main thread processes the next TPU batch.
- `compact` adds a 320-frame TPU shape to overlap mode for batches that fit. Longer or mixed batches keep the original padding. This may require an extra compilation.

The benchmark leaves the WebUI settings unchanged. Set `RVC_TPU_PITCH_MODE=standard` to use the sequential fallback, or unset it to restore compact mode.

## Large TPU training runs

To compare the current single-chip loaders on an extracted experiment, run `env/bin/python -u scripts/benchmark_tpu_training.py --model MODEL --steps 50 --device-checks`. The script uses the experiment's real file list, including any configured mute entries, and reads the sample rate and feature width from its config. Each trial starts with fresh weights and skips checkpoint reads and writes. The script reports synchronized throughput after ten warmup steps and rejects nonfinite mean losses or skipped updates. Omit `--device-checks` to skip the experimental third trial.

Keep the experiment on local storage. After extraction, check the eligible clip and steps-per-epoch counts printed at startup. At batch size four on one chip, 100,000 eligible clips take about 25,000 steps per epoch. Duration limits, accumulation and bucket padding affect this count. The sampler excludes clips with 100 or fewer frames and the loader caps clips at 900 frames. Use slicing for long recordings.

TPU training automatically shares a memory-mapped index in `logs/MODEL/.training-cache` across local ranks and workers. Rank zero checks source sizes and modification times at startup. The first launch builds the index.

Benchmarks and training accept existing file lists with gaps in speaker IDs. The generator allocates at least one more row than the highest ID. No re-extraction or metadata edits are needed. On resume, existing rows keep their IDs and weights. Any added rows start with fresh weights and zero optimizer moments. Keep the file list order and speaker identities fixed when resuming.

If many small reads limit throughput, pack the finished experiment once from the repository root. Replace `MODEL` and the example sample rate below. Packing needs approximately one extra copy of the listed audio and label files.

```bash
python -m rvc.train.training_cache logs/MODEL
python rvc/train/train.py --model-name MODEL --sample-rate 40000 --gpus tpu \
  --batch-size 4 --benchmark --total-steps 100
```

The loader automatically uses matching `.training-shards` files, with one record read per clip. Keep the original files in place. Move the shard directory aside before changing the dataset or repacking. Use `--no-training-cache` to bypass both caches or `--training-cache` to test them on CPU. All ranks need access to the same experiment.

- Tune `--loader-workers` and `--prefetch-factor` per device. The TPU defaults are up to four workers and four queued batches per worker on one chip, two on multiple chips. Use zero workers to load in the trainer process. For the WebUI set `RVC_LOADER_WORKERS` and `RVC_PREFETCH_FACTOR` before launch.
- Compare the benchmark with and without experimental `--tpu-device-checks` (`RVC_TPU_DEVICE_CHECKS=1`). This uses conditional AdamW updates to avoid reading a scalar back after each backward pass. Skipped updates are reported at logging intervals. With EMA enabled the generator keeps its regular host check. Benchmark mode skips checkpointing and logging, so also verify a save and resume with the target TPU configuration.
- Index generation switches to incremental MiniBatchKMeans above 200,000 feature frames. This bounds the feature buffer at 32,768 frames during clustering. Results can differ from a full-array fit.
- In the Colab notebook, use `INCLUDE_DATASET = True` for the initial Drive backup, after changing data and for a full restore. Use `False` between dataset changes to copy models and metadata without rewriting the training archive. Stop training before backup. Local training caches are excluded.

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
- [RVC-Realtime-GUI](https://github.com/niel-blue/RVC-Realtime-GUI/)
- [tgm_hifigan](https://github.com/mrtigermeat/tgm_hifigan) by tigermeat (CC BY-NC 4.0)
