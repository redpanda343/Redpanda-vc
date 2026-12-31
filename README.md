<p align="center">
  <img src="assets/applio_mascot.png" alt="Redpanda-VC mascot" width="180">
</p>

<h1 align="center">Redpanda-VC</h1>

<p align="center">
  A fork of <a href="https://github.com/IAHispano/Applio">Applio</a> focused on improving the quality of RVC voice conversion.
</p>

<p align="center">
  <a href="https://ko-fi.com/lyery">
    <img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Support on Ko-fi">
  </a>
</p>

## What makes Redpanda-VC different

Most RVC forks still rely on the same original RVC pretrained model from years ago. **Redpanda-VC comes with a brand-new pretrained model that I trained myself** — it doesn't use or build on the original RVC pretrained model, and it's unique to this fork.

The custom pretrained model downloads automatically the first time you launch the app, so you can start training cleaner, better-sounding voice models right away without having to hunt down extra weights.

## What you can do with it

- **Train better-sounding voice models** with Redpanda-VC's own pretrained model, supporting single-speaker and multi-speaker datasets as well as multi-GPU training.
- **Convert audio in the WebUI** — single clips, full folders in batch mode, or multiple voice models at once.
- **Real-time voice conversion** right in your browser (including `--share` sessions and multi-GPU workers) or through the standalone Windows desktop app (`run-realtime-gui.bat`).
- **Monitor training** directly from the built-in TensorBoard tab.

## Getting Started

### Windows

1. Run `run-install.bat` to create the environment and install dependencies.
2. Run `run-applio.bat` to start the WebUI.
3. *(Optional)* Run `run-realtime-gui.bat` for the standalone desktop real-time voice changer.

### Linux

1. Run `./run-install.sh` to create the environment and install dependencies.
2. Run `./run-applio.sh` to start the WebUI.

> On Linux, make sure `ffmpeg` is installed, and install `libportaudio2` if you plan to use real-time voice conversion.

All required models — including Redpanda-VC's custom pretrained model — download automatically on first launch.

## Support the Project

Training a brand-new pretrained model from the ground up is genuinely expensive. Unlike a simple UI fork, pushing RVC's audio quality forward takes days and weeks of rented cloud GPUs, long runs, failed experiments, and retraining until the results actually sound better — all paid out of pocket.

Redpanda-VC and its custom pretrained model are shared completely free for everyone, with no paywalls or locked weights. If this fork helps you get cleaner voice models or saves you time, please consider supporting the project on Ko-fi:

[![Support on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/lyery)

**Every donation goes straight toward GPU compute** — paying for the GPU hours needed to train even stronger pretrained models, run new quality experiments, and keep releasing everything free to the community. Even a single coffee directly funds more training time for the next pretrain: **[ko-fi.com/lyery](https://ko-fi.com/lyery)**.

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [HiFi-GAN](https://github.com/jik876/hifi-gan) by Jungil Kong (MIT)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
