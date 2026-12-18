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

## Full HiFi-GAN multi-scale discriminator

Enable **Training → Advanced Settings → Full HiFi-GAN MSD** or pass `--full-msd` to either training CLI. The three waveform discriminators process the original audio and two successively downsampled copies. This uses more VRAM than the default compact discriminator. The period and optional V3 STFT branches stay unchanged.

The trainer keeps the default pretrained generator and skips incompatible default discriminator weights. For custom discriminator weights or a resumed run, match the checkpoint's **Full HiFi-GAN MSD** and **V3 Discriminator** settings.

## Multi-speaker training

Numeric speaker folders keep their IDs. The trainer reserves a row for every ID from zero through the highest ID in the file list, including gaps. Use consecutive IDs starting at zero to minimize memory use. Existing file lists work without re-extracting features.

Keep speaker IDs stable when resuming. If new IDs exceed the checkpoint's capacity, the trainer adds rows with fresh weights and zero optimizer moments while preserving existing rows.

## Multi-GPU training

- Set **GPU Number** under **Training → Advanced Settings** (e.g. `0-1`). Batch size and duration limits apply **per GPU**.
- Optional multi-GPU and Linux CUDA tuning settings are under **Training → Advanced Settings** (gradient accumulation, DDP gradient precision, `torch.compile`, CUDA Graphs, frame padding, cuDNN autotuning, TF32, DDP bucket autotuning, and NCCL diagnostics).
- CUDA training enables cuDNN autotuning by default. It works best with repeated input shapes and can increase startup time and peak VRAM use. To disable it, uncheck **cuDNN autotuning** in the Linux WebUI or pass `--no-cudnn-benchmark` to either training CLI.
- Run `python rvc/train/train.py --help` for all CLI flags, or pass `--benchmark` to measure throughput without writing checkpoints.

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [HiFi-GAN](https://github.com/jik876/hifi-gan) by Jungil Kong (multi-scale discriminator, MIT)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
- [RVC-Realtime-GUI](https://github.com/niel-blue/RVC-Realtime-GUI/)
- [tgm_hifigan](https://github.com/mrtigermeat/tgm_hifigan) by tigermeat (CC BY-NC 4.0)
