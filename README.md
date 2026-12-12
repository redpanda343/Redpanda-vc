<p align="center">
  <img src="assets/applio_mascot.png" alt="Applio mascot" width="180">
</p>

# redpanda-vc

A fork of [Applio](https://github.com/IAHispano/Applio) for training RVC voice models and running batch and realtime voice conversion. The desktop realtime GUI launches with `run-realtime-gui.bat`.

The WebUI realtime tab supports multiple GPUs through isolated inference workers. Set Inference Device to Automatic to assign each new stream to an available GPU, or select a specific GPU. Separate browser tabs or users can run streams on different GPUs. Each stream stays on one GPU to preserve its audio state. Additional GPUs increase concurrent capacity.

Browser realtime audio uses a binary WebSocket connection, including with `--share`, and falls back to HTTP streaming when WebSockets are unavailable. Audio queues are bounded to avoid accumulating delay on slow connections. Install the updated requirements before launching.

## Training on two GPUs

Set **GPU Number** under **Advanced Settings** to `0-1`. Batch size and the audio duration limit apply **per GPU**. With the duration limit disabled, batch 8 on one GPU and batch 4 on two GPUs process the same eight clips per optimizer step. Keeping batch 8 on both GPUs processes 16 clips per step and changes the number of updates per epoch.

To measure speed on a two-GPU Linux host, use a preprocessed experiment with extracted features. Replace `my_voice` and the sample rate below and include the same vocoder and version options as your training run.

```bash
python rvc/train/train.py --benchmark --model-name my_voice --sample-rate 40000 --total-steps 100 --gpus 0 --batch-size 8
python rvc/train/train.py --benchmark --model-name my_voice --sample-rate 40000 --total-steps 100 --gpus 0-1 --batch-size 4
```

Each run starts fresh, warms up for 10 steps, then times 100 updates including data loading. It skips checkpoint reads, saves and TensorBoard logging. Divide the two-GPU clips/s by the one-GPU clips/s to get the speedup. Repeat with larger equal global batches if communication dominates.

**Gradient Accumulation Steps** (`--grad-accum-steps`) sets how many micro-batches contribute to one optimizer update. With accumulation enabled, the trainer buffers the inputs, updates the discriminator, then reruns the generator with the same random crops and noise. This keeps one micro-batch's activations in memory at a time. It saves intermediate DDP gradient synchronizations at the cost of an extra generator forward pass. Compare clips/s with accumulation set to 1 and 2 on your hardware.

Linux CUDA training uses NCCL with 50 MiB gradient buckets by default. Mixed-precision runs use BF16 communication on supported Ampere or newer GPUs, or pre-divided FP16 on older GPUs during FP16 training. Both halve the gradient payload compared with FP32 and can change rounding. Choose `fp32` under **DDP Gradient Precision** or pass `--ddp-reduce-dtype fp32` for full-precision reductions. Windows uses Gloo with CPU copies.

### Linux CUDA performance

Open **Training → Advanced Settings → Linux CUDA performance**. All settings below are opt-in. Compare clips/s on the same host with the same batch sizes. The first few steps can take longer when compiling or tuning.

| WebUI option | Training script flag | What it does |
| --- | --- | --- |
| Selective torch.compile | `--torch-compile decoder`, `discriminator`, or `both` | Compiles the fixed-segment vocoder decoder and/or each sub-discriminator pair in place so DDP still overlaps backward all-reduces across sub-discriminators. The encoders, flow, DDP wrappers and optimizers stay eager. Checkpoint keys stay the same. |
| CUDA Graphs | `--cuda-graphs` | Requests PyTorch's [reduce-overhead mode](https://docs.pytorch.org/docs/2.14/generated/torch.compile.html) for the selected modules (falls back to default compile on the decoder during gradient accumulation). Capture depends on graph eligibility and can increase VRAM usage. Use `TORCH_LOGS=perf_hints` to diagnose skipped captures. |
| Pad to a multiple of frames | `--pad-to-frames 16` | Reduces the number of input shapes by padding features and spectrograms. Masks keep the original lengths. The batch duration limit takes precedence. |
| cuDNN autotuning | `--cudnn-benchmark` | Tests convolution algorithms for each new shape. Try it with aligned padding if your clips vary in length. |
| Allow TF32 | `--allow-tf32` | Allows lower-precision FP32 matrix multiplication and convolution on Ampere and newer GPUs. This can change training results. |
| Tune DDP bucket size | `--ddp-autotune` | Times 16, 25, 50 and 100 MiB buckets plus any distinct `--ddp-bucket-cap-mb` value. Each trial uses fresh workers, 10 warmup updates and 20 measured updates. The fastest setting applies to this run only. |
| NCCL diagnostics | `--nccl-diagnostics` | Prints host topology, CUDA peer access, and enables NCCL initialization and transport logs. Existing NCCL environment settings take precedence. Host GPU numbers can differ from CUDA device IDs in containers. |

Peer access indicates hardware capability. Check the NCCL logs under `--nccl-diagnostics` to see which transport the workers actually use. Tuning trials skip checkpoint loading and saving. After tuning, normal training resumes from the latest checkpoint unless cleanup was selected.

To try the decoder and bucket tuner without writing checkpoints, run

```bash
python rvc/train/train.py --benchmark --model-name my_voice --sample-rate 40000 --total-steps 100 --gpus 0-1 --batch-size 4 --torch-compile decoder --ddp-autotune
```

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
- [RVC-Realtime-GUI](https://github.com/niel-blue/RVC-Realtime-GUI/)
- [tgm_hifigan](https://github.com/mrtigermeat/tgm_hifigan) by tigermeat (CC BY-NC 4.0)
