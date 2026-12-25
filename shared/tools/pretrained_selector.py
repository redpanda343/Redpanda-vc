import os


def pretrained_selector(vocoder, sample_rate, version="v2"):
    sr = int(sample_rate)
    if version != "v2":
        raise ValueError(f"Unsupported RVC version for training: {version}")
    if vocoder.lower() == "refinegan" and sr == 24000:
        from shared.tools.prerequisites_download import ensure_refinegan_pretrained

        return ensure_refinegan_pretrained(sr)
    if vocoder.lower() == "hifi-gan" and sr == 22000:
        from shared.tools.prerequisites_download import ensure_hifigan_22k_pretrained

        return ensure_hifigan_22k_pretrained()
    if sr not in (22000, 24000):
        raise ValueError(
            f"Unsupported sample rate for training: {sr} Hz (supported: 22000, 24000)."
        )

    base_path = os.path.join("models", "pretraineds", f"{vocoder.lower()}")
    path_g = os.path.join(base_path, f"f0G{str(sr)[:2]}k.pth")
    path_d = os.path.join(base_path, f"f0D{str(sr)[:2]}k.pth")

    if os.path.exists(path_g) and os.path.exists(path_d):
        return path_g, path_d
    return "", ""
