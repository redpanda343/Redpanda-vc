import os


def pretrained_selector(vocoder, sample_rate, version="v2"):
    sr = int(sample_rate)
    if version != "v2":
        raise ValueError(f"Unsupported RVC version for training: {version}")
    if sr != 22000:
        raise ValueError(
            f"Unsupported sample rate for training: {sr} Hz (only 22000 Hz is supported)."
        )
    if vocoder.lower() == "hifi-gan":
        from shared.tools.prerequisites_download import ensure_hifigan_22k_pretrained

        return ensure_hifigan_22k_pretrained()

    base_path = os.path.join("models", "pretraineds", f"{vocoder.lower()}")
    path_g = os.path.join(base_path, "f0G22k.pth")
    path_d = os.path.join(base_path, "f0D22k.pth")

    if os.path.exists(path_g) and os.path.exists(path_d):
        return path_g, path_d
    return "", ""
