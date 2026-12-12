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

Linux CUDA training uses NCCL with 50 MB gradient buckets (`--ddp-bucket-cap-mb`) and defers spectrogram STFTs onto the GPU to avoid CPU DataLoader bottlenecks. Mixed-precision runs (FP16 or BF16) automatically halve gradient traffic using BF16 communication on Ampere+ GPUs (or pre-divided FP16 communication on older CUDA GPUs such as 2× T4). Pass `--ddp-reduce-dtype fp32` (or choose `fp32` under **DDP Gradient Precision**) for full-precision reductions. If two-GPU throughput still lags on Linux, inspect PCIe topology and NCCL transport with `nvidia-smi topo -m` and `NCCL_DEBUG=INFO`. Windows uses Gloo with CPU copies, which limits multi-GPU scaling.

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
- [RVC-Realtime-GUI](https://github.com/niel-blue/RVC-Realtime-GUI/)
- [tgm_hifigan](https://github.com/mrtigermeat/tgm_hifigan) by tigermeat (CC BY-NC 4.0)
