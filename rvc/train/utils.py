import glob
import os
from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

MATPLOTLIB_FLAG = False


def replace_keys_in_dict(d, old_key_part, new_key_part):
    """Recursively replace substrings in dictionary keys."""
    updated_dict = OrderedDict() if isinstance(d, OrderedDict) else {}
    for key, value in d.items():
        new_key = (
            key.replace(old_key_part, new_key_part) if isinstance(key, str) else key
        )
        updated_dict[new_key] = (
            replace_keys_in_dict(value, old_key_part, new_key_part)
            if isinstance(value, dict)
            else value
        )
    return updated_dict


def _adapt_optimizer_state(optimizer_state, optimizer):
    """Carry over optimizer backend flags and weight decay onto resumed param groups."""
    overrides = {
        key: optimizer.defaults[key]
        for key in ("fused", "foreach")
        if key in optimizer.defaults
    }
    saved_groups = optimizer_state["param_groups"]
    current_groups = optimizer.param_groups
    adapted_groups = []
    for idx, saved_group in enumerate(saved_groups):
        merged = dict(saved_group, **overrides)
        if idx < len(current_groups) and "weight_decay" in current_groups[idx]:
            merged["weight_decay"] = current_groups[idx]["weight_decay"]
        adapted_groups.append(merged)
    return dict(optimizer_state, param_groups=adapted_groups)


def _extend_speaker_rows(checkpoint, target):
    """Append initialized rows to emb_g if new speakers were added before resuming."""
    key = "emb_g.weight"
    saved = checkpoint["model"].get(key)
    if saved is None:
        return None
    weight = target.emb_g.weight
    if saved.shape == weight.shape:
        return None
    if saved.ndim != 2 or saved.shape[1] != weight.shape[1] or len(saved) > len(weight):
        raise ValueError(f"Incompatible speaker embedding {saved.shape} for {weight.shape}.")
    extra = weight.detach()[len(saved) :].cpu()
    checkpoint["model"][key] = torch.cat((saved, extra.to(saved.dtype)))
    return saved.shape


def load_checkpoint(checkpoint_path, model, optimizer=None, load_opt=1):
    """Load a training checkpoint into a model and optionally its optimizer."""
    assert os.path.isfile(
        checkpoint_path
    ), f"Checkpoint file not found: {checkpoint_path}"

    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_dict = replace_keys_in_dict(
        replace_keys_in_dict(
            checkpoint_dict, ".weight_v", ".parametrizations.weight.original1"
        ),
        ".weight_g",
        ".parametrizations.weight.original0",
    )

    target = model.module if hasattr(model, "module") else model
    saved_state_dict = checkpoint_dict["model"]
    model_keys = target.state_dict().keys()
    missing = [key for key in model_keys if key not in saved_state_dict]
    unexpected = [key for key in saved_state_dict if key not in model_keys]
    if missing or unexpected:
        raise ValueError(
            f"'{checkpoint_path}' does not match the model "
            f"(missing: {', '.join(missing[:5]) or 'none'}; "
            f"unexpected: {', '.join(unexpected[:5]) or 'none'})."
        )
    old_speaker_shape = _extend_speaker_rows(checkpoint_dict, target)
    target.load_state_dict(saved_state_dict)

    if optimizer and load_opt == 1:
        optimizer.load_state_dict(
            _adapt_optimizer_state(checkpoint_dict["optimizer"], optimizer)
        )
        if old_speaker_shape is not None:
            weight = target.emb_g.weight
            state = optimizer.state.get(weight, {})
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.shape == old_speaker_shape:
                    extra = value.new_zeros((len(weight) - len(value), weight.shape[1]))
                    state[key] = torch.cat((value, extra))

    extra_out = {
        key: value
        for key, value in checkpoint_dict.items()
        if key not in ("model", "optimizer", "iteration", "learning_rate", "scaler")
    }
    return (
        model,
        optimizer,
        checkpoint_dict.get("learning_rate", 0),
        checkpoint_dict["iteration"],
        checkpoint_dict.get("scaler", {}),
        extra_out,
    )


def save_checkpoint(
    model, optimizer, learning_rate, iteration, checkpoint_path, scaler, extra=None
):
    """Save the model, optimizer, and scaler state to a checkpoint file."""
    state_dict = (
        model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    )
    checkpoint_data = {
        "model": state_dict,
        "iteration": iteration,
        "optimizer": optimizer.state_dict(),
        "learning_rate": learning_rate,
        "scaler": scaler.state_dict(),
        **(extra or {}),
    }

    torch.save(
        replace_keys_in_dict(
            replace_keys_in_dict(
                checkpoint_data, ".parametrizations.weight.original1", ".weight_v"
            ),
            ".parametrizations.weight.original0",
            ".weight_g",
        ),
        checkpoint_path,
    )


def summarize(
    writer,
    global_step,
    scalars={},
    histograms={},
    images={},
    audios={},
    audio_sample_rate=22050,
):
    """Log scalars, histograms, images, and audios to a TensorBoard writer."""
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sample_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth"):
    """Return the most recently modified checkpoint matching regex in dir_path."""
    checkpoints = glob.glob(os.path.join(dir_path, regex))
    return max(checkpoints, key=os.path.getmtime) if checkpoints else None


def plot_spectrogram_to_numpy(spectrogram):
    """Render a spectrogram array as an RGB numpy image for TensorBoard."""
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        plt.switch_backend("Agg")
        MATPLOTLIB_FLAG = True

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.xlabel("Frames")
    plt.ylabel("Channels")
    plt.tight_layout()

    fig.canvas.draw()
    buf = fig.canvas.renderer.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    data = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[..., :3]

    plt.close(fig)
    return data


def load_wav_to_torch(full_path):
    """Load an audio file as a float32 tensor and sample rate."""
    data, sample_rate = sf.read(full_path, dtype="float32")
    return torch.FloatTensor(data), sample_rate


def load_filepaths_and_text(filename, split="|"):
    """Load pipe-delimited dataset manifest entries."""
    with open(filename, encoding="utf-8") as f:
        return [line.strip().split(split) for line in f]


class HParams:
    """Dictionary-backed hyperparameter container with attribute access."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            self[k] = HParams(**v) if isinstance(v, dict) else v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return repr(self.__dict__)
