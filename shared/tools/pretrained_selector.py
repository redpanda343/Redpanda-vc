from shared.tools.prerequisites_download import ensure_hifigan_32k_pretrained


def pretrained_selector(vocoder="HiFi-GAN", sample_rate=32000, version="v2"):
    if version != "v2":
        raise ValueError(f"Unsupported RVC version for training: {version}")
    if int(sample_rate) != 32000:
        raise ValueError(f"Unsupported sample rate for training: {sample_rate} Hz (only 32000 Hz is supported).")
    if str(vocoder).lower() != "hifi-gan":
        raise ValueError(f"Unsupported vocoder for training: {vocoder} (only HiFi-GAN is supported).")
    return ensure_hifigan_32k_pretrained()
