<p align="center">
  <img src="desktop/ui/redpanda-aero.png" alt="Redpanda VC mascot" width="160">
</p>

# Redpanda VC

Desktop app, browser WebUI, and CLI for local **RVC** (`.pth`) and **Causal Voice Changer** (`.cvc`) training, audio conversion, and realtime voice conversion.

## Features

- **Inference** — Convert single files or folders with `.pth` or `.cvc` models.
- **Training** — Train RVC models (preprocess, extract, train, index) or fine-tune `.cvc` voices.
- **Realtime** — Live microphone conversion for RVC and CVC with optional RNNoise denoising.
- **TensorBoard** — Built-in training metrics dashboard.

## Quick Start

### Desktop App
Run `Redpanda.exe` (Windows) or `redpanda` (Linux). First launch bootstraps Python + PyTorch automatically.

Build from source (Rust + WebView2 on Windows, or GTK/WebKit2GTK + PortAudio + FFmpeg on Linux):
```sh
cargo build --release --locked --manifest-path desktop/Cargo.toml
```

### Browser WebUI
Run `run-install.bat` / `run-install.sh`, then start the WebUI with `run-web.bat` / `run-web.sh` or:
```sh
python core.py web --host 127.0.0.1 --port 7860
```
For remote access, pass `--host 0.0.0.0 --no-open --auth user:password`.

### CLI
```sh
python core.py --help
python core.py train --help
python core.py infer --help
python core.py causal-infer --help
python -m causalvc.build --help
```

## Credits

- [Applio](https://github.com/IAHispano/Applio)
- [Causal Voice Changer v0.4.5](https://github.com/mojowozo/Causal-Voice-Changer/tree/4e9898e9d219d1e6b945346e326cc8a42321a1be) by Mojobones (MIT)
- [ContentVec](https://github.com/auspicious3000/contentvec/)
- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD)
- [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RMVPE](https://github.com/yxlllc/RMVPE)
- [RNNoise](https://github.com/xiph/rnnoise)
- [RVC-Realtime-GUI](https://github.com/niel-blue/RVC-Realtime-GUI/)
