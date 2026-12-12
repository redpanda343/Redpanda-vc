<p align="center">
  <img src="assets/applio_mascot.png" alt="Applio mascot" width="180">
</p>

# redpanda-vc

A fork of [Applio](https://github.com/IAHispano/Applio) for training RVC voice models and running batch and realtime voice conversion.

## Realtime

- **Desktop GUI:** launch with `run-realtime-gui.bat`.
- **WebUI:** supports multiple GPUs via isolated workers (`Automatic` assigns each stream to an available GPU) and uses binary WebSockets (including with `--share`, with HTTP fallback).

## Multi-GPU training

- Set **GPU Number** under **Training → Advanced Settings** (e.g. `0-1`). Batch size and duration limits apply **per GPU**.
- Optional multi-GPU and Linux CUDA tuning settings are under **Training → Advanced Settings** (gradient accumulation, DDP gradient precision, `torch.compile`, CUDA Graphs, frame padding, cuDNN autotuning, TF32, DDP bucket autotuning, and NCCL diagnostics).
- Run `python rvc/train/train.py --help` for all CLI flags, or pass `--benchmark` to measure throughput without writing checkpoints.

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
- [RVC-Realtime-GUI](https://github.com/niel-blue/RVC-Realtime-GUI/)
- [tgm_hifigan](https://github.com/mrtigermeat/tgm_hifigan) by tigermeat (CC BY-NC 4.0)
