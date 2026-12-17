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

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
- [RVC-Realtime-GUI](https://github.com/niel-blue/RVC-Realtime-GUI/)
- [tgm_hifigan](https://github.com/mrtigermeat/tgm_hifigan) by tigermeat (CC BY-NC 4.0)
