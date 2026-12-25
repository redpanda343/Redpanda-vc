import os


def pretrained_selector(vocoder, sample_rate, version="v2", convert_pretrain=False):
    sr = int(sample_rate)
    if version != "v2":
        raise ValueError(f"Unsupported RVC version for training: {version}")
    if sr not in (22000, 32000):
        raise ValueError(
            f"Unsupported sample rate for training: {sr} Hz (only 22000 and 32000 Hz are supported)."
        )
    if convert_pretrain:
        if vocoder.lower() != "hifi-gan":
            raise ValueError("Convert Pretrain is only supported for HiFi-GAN.")
        from shared.tools.prerequisites_download import ensure_hifigan_22k_pretrained

        path_g, _ = ensure_hifigan_22k_pretrained()
        return path_g, ""
    if vocoder.lower() == "hifi-gan" and sr == 22000:
        from shared.tools.prerequisites_download import ensure_hifigan_22k_pretrained

        return ensure_hifigan_22k_pretrained()

    suffix = f"{sr // 1000}k.pth"
    base_path = os.path.join("models", "pretraineds", f"{vocoder.lower()}")
    path_g = os.path.join(base_path, f"f0G{suffix}")
    path_d = os.path.join(base_path, f"f0D{suffix}")

    if os.path.exists(path_g) and os.path.exists(path_d):
        return path_g, path_d
    return "", ""
