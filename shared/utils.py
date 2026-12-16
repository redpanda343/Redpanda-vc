import collections
import csv
import functools
import importlib.metadata
import inspect
import os
import shutil
import sys
import tempfile
import soxr
import librosa
import soundfile as sf
import numpy as np
import re
import unicodedata
import wget
from torch import nn

import logging
import warnings

from shared.file_hash import cached_sha256, sha256 as _sha256
from shared.tpu import is_tpu_device

# Remove this to see warnings about transformers models
warnings.filterwarnings("ignore")

logging.getLogger("fairseq").setLevel(logging.ERROR)
logging.getLogger("faiss.loader").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

now_dir = os.getcwd()
sys.path.append(now_dir)


def _top_level_names(distribution):
    declared = (distribution.read_text("top_level.txt") or "").split()
    if declared:
        return declared
    record = distribution.read_text("RECORD")
    if record is None:
        return importlib.metadata._top_level_inferred(distribution)
    names = set()
    for row in csv.reader(record.splitlines()):
        if row:
            parts = importlib.metadata.PackagePath(row[0]).parts
            names.add(parts[0] if len(parts) > 1 else inspect.getmodulename(row[0]) or row[0])
    return [name for name in names if "." not in name]


def packages_distributions():
    mapping = collections.defaultdict(list)
    for distribution in importlib.metadata.distributions():
        for name in _top_level_names(distribution):
            mapping[name].append(distribution.metadata["Name"])
    return dict(mapping)


importlib.metadata.packages_distributions = packages_distributions


@functools.cache
def hubert_model_class():
    from transformers import HubertModel

    logging.getLogger("transformers").setLevel(logging.ERROR)

    class HubertModelWithFinalProj(HubertModel):
        def __init__(self, config):
            super().__init__(config)
            self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

    return HubertModelWithFinalProj


def get_embedding_metadata(embedder_model, version="v2"):
    if embedder_model not in {"contentvec", "spin-v2"}:
        raise ValueError(f"Unsupported embedder model: {embedder_model}")
    if version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported RVC version: {version}")
    if version == "v1" and embedder_model != "contentvec":
        raise ValueError("RVC v1 requires the ContentVec embedder.")
    if version == "v1":
        return {
            "embedder_model": embedder_model,
            "version": version,
            "feature_dim": 256,
            "feature_output": "hidden_states[9]+final_proj",
            "feature_fingerprint": "contentvec-v1-hidden9-final-proj",
        }
    return {
        "embedder_model": embedder_model,
        "version": version,
        "feature_dim": 768,
        "feature_output": "last_hidden_state",
        "feature_fingerprint": embedder_model,
    }


def load_audio_16k(file):
    try:
        audio, sr = sf.read(file, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        if sr != 16000:
            audio = soxr.resample(audio, sr, 16000, quality="HQ")
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)


def load_audio(file, sample_rate):
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        audio, sr = sf.read(file)
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)
        if sr != sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.flatten()


def load_audio_infer(
    file,
    sample_rate,
):
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        if not os.path.isfile(file):
            raise FileNotFoundError(f"File not found: {file}")
        audio, sr = sf.read(file)
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)
        if sr != sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")
    return np.array(audio).flatten()


def format_title(title):
    formatted_title = unicodedata.normalize("NFC", title)
    formatted_title = re.sub(r"[\u2500-\u257F]+", "", formatted_title)
    formatted_title = re.sub(r"[^\w\s.-]", "", formatted_title, flags=re.UNICODE)
    formatted_title = re.sub(r"\s+", "_", formatted_title)
    return formatted_title


CONTENTVEC_SHA256 = "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e"
CONTENTVEC_CONFIG_SHA256 = "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b"
V1_FEATURE_LAYER = 9


def _file_sha256(file_path):
    return cached_sha256(file_path)


def _download_file(url, destination_path, expected_sha256=None):
    directory = os.path.dirname(destination_path)
    os.makedirs(directory, exist_ok=True)
    temporary_directory = tempfile.mkdtemp(
        dir=directory, prefix=f".{os.path.basename(destination_path)}.", suffix=".part"
    )
    try:
        print(f"Downloading {url} to {directory}...")
        temporary_path = wget.download(
            url, out=os.path.join(temporary_directory, os.path.basename(destination_path))
        )

        if expected_sha256 is not None and _sha256(temporary_path) != expected_sha256:
            raise RuntimeError(
                f"Checksum verification failed for {destination_path}. "
                "The downloaded ContentVec file does not match Applio."
            )

        os.replace(temporary_path, destination_path)
    finally:
        shutil.rmtree(temporary_directory, ignore_errors=True)


def extract_embedding_features(model, source, version):
    import torch

    with torch.amp.autocast(device_type=source.device.type, enabled=False):
        source = source.float()
        if version == "v1":
            output = model(
                source,
                output_hidden_states=True,
                return_dict=True,
            )
            return model.final_proj(output.hidden_states[V1_FEATURE_LAYER])
        if version == "v2":
            return model(
                source,
                output_hidden_states=False,
                return_dict=True,
            ).last_hidden_state
    raise ValueError(f"Unsupported RVC version: {version}")


def extract_embedding_features_tpu(model, source, orig_len, orig_frames, version):
    """
    Fixed-shape FP32 HuBERT/ContentVec forward pass with exact valid-length
    masking through layer-0 GroupNorm, pos_conv_embed, and Transformer attention.
    """
    import torch

    if version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported RVC version: {version}")

    with torch.amp.autocast(device_type=source.device.type, enabled=False):
        source = source.float()
        device = source.device
        dtype = torch.float32
        batch_size = int(source.shape[0])
        orig_lens = (
            orig_len
            if isinstance(orig_len, (list, tuple))
            else [int(orig_len)] * batch_size
        )
        orig_frames_list = (
            orig_frames
            if isinstance(orig_frames, (list, tuple))
            else [int(orig_frames)] * batch_size
        )

        if getattr(model.config, "feat_extract_norm", "group") == "group":
            conv0 = model.feature_extractor.conv_layers[0]
            hidden = conv0.conv(source.unsqueeze(1))
            t0_total = hidden.shape[-1]
            k0 = int(conv0.conv.kernel_size[0])
            s0 = int(conv0.conv.stride[0])
            m0 = torch.zeros((batch_size, 1, t0_total), dtype=dtype)
            for b_idx, o_len in enumerate(orig_lens):
                t0_valid = max(1, (int(o_len) - k0) // s0 + 1)
                m0[b_idx, :, :t0_valid] = 1.0
            m0 = m0.to(device)
            denom = m0.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mean = (hidden * m0).sum(dim=-1, keepdim=True) / denom
            var = (((hidden - mean) * m0) ** 2).sum(dim=-1, keepdim=True) / denom
            hidden = (hidden - mean) / torch.sqrt(var + conv0.layer_norm.eps)
            hidden = (
                hidden * conv0.layer_norm.weight[:, None]
                + conv0.layer_norm.bias[:, None]
            )
            hidden = conv0.activation(hidden)
            for conv_layer in model.feature_extractor.conv_layers[1:]:
                hidden = conv_layer(hidden)
            extract_features = hidden
        else:
            extract_features = model.feature_extractor(source)

        extract_features = extract_features.transpose(1, 2)
        pad_frames = extract_features.shape[1]
        proj = model.feature_projection(extract_features)
        hidden_states = proj[0] if isinstance(proj, tuple) else proj

        frame_mask = torch.zeros((batch_size, pad_frames, 1), dtype=dtype)
        attn_bias = torch.zeros((batch_size, 1, pad_frames, pad_frames), dtype=dtype)
        min_val = torch.finfo(dtype).min
        for b_idx, o_frames in enumerate(orig_frames_list):
            o_f = int(o_frames)
            frame_mask[b_idx, :o_f, :] = 1.0
            attn_bias[b_idx, :, :, o_f:] = min_val
        frame_mask = frame_mask.to(device)
        attn_bias = attn_bias.to(device)

        hidden_states = hidden_states * frame_mask
        position_embeddings = model.encoder.pos_conv_embed(hidden_states)
        hidden_states = hidden_states + position_embeddings
        if not getattr(model.config, "do_stable_layer_norm", False):
            hidden_states = model.encoder.layer_norm(hidden_states)
        hidden_states = model.encoder.dropout(hidden_states)
        hidden_states = hidden_states * frame_mask

        all_hidden_states = () if version == "v1" else None
        for layer in model.encoder.layers:
            if version == "v1":
                all_hidden_states = all_hidden_states + (hidden_states,)
            layer_outputs = layer(hidden_states, attention_mask=attn_bias)
            hidden_states = layer_outputs[0]

        if getattr(model.config, "do_stable_layer_norm", False):
            hidden_states = model.encoder.layer_norm(hidden_states)
        if version == "v1":
            all_hidden_states = all_hidden_states + (hidden_states,)
            return model.final_proj(all_hidden_states[V1_FEATURE_LAYER])
        return hidden_states


def extract_embedding_features_batch_tpu(
    model,
    audios,
    version,
    device,
    batch_size=8,
    bucket_samples=64000,
):
    """
    Fixed-shape bucketed FP32 embedding extraction for TPU mathematically
    equivalent to running each clip independently.
    """
    import torch

    if not audios:
        return []
    if version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported RVC version: {version}")

    batch_size = max(1, int(batch_size))
    normalize = bool(getattr(model, "audio_requires_normalization", False))
    buckets = {}
    for orig_idx, audio in enumerate(audios):
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        if normalize:
            wav = torch.nn.functional.layer_norm(wav, wav.shape)
        orig_len = int(wav.shape[-1])
        orig_frames = int(model._get_feat_extract_output_lengths(orig_len))
        pad_len = max(
            bucket_samples,
            ((orig_len + bucket_samples - 1) // bucket_samples) * bucket_samples,
        )
        buckets.setdefault(pad_len, []).append(
            (orig_idx, wav, orig_len, orig_frames)
        )

    outputs = [None] * len(audios)
    with torch.no_grad():
        for pad_len, items in buckets.items():
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                valid_count = len(batch)
                padded_tensors = []
                orig_lens = []
                orig_frames_list = []
                for idx in range(batch_size):
                    if idx < valid_count:
                        _, wav, o_len, o_frames = batch[idx]
                        if pad_len > o_len:
                            wav = torch.nn.functional.pad(wav, (0, pad_len - o_len))
                        padded_tensors.append(wav)
                        orig_lens.append(o_len)
                        orig_frames_list.append(o_frames)
                    else:
                        padded_tensors.append(torch.zeros(pad_len, dtype=torch.float32))
                        orig_lens.append(orig_lens[-1])
                        orig_frames_list.append(orig_frames_list[-1])

                batch_tensor = torch.stack(padded_tensors, dim=0).to(
                    device=device, dtype=torch.float32
                )
                result = extract_embedding_features_tpu(
                    model, batch_tensor, orig_lens, orig_frames_list, version
                )
                result_np = result.float().cpu().numpy()
                for idx in range(valid_count):
                    orig_idx, _, _, o_frames = batch[idx]
                    outputs[orig_idx] = result_np[idx, :o_frames].copy()

    return outputs


def extract_embedding_features_batch(
    model,
    audios,
    version,
    device,
    max_batch_size=32,
    max_batch_samples=16000 * 64,
):
    """
    Batched FP32 embedding extraction mathematically equivalent to calling
    `extract_embedding_features` on each clip independently.

    Waveforms are normalized individually when required and grouped by exact
    length through `feature_extractor` so `feat_extract_norm='group'` never sees
    padding zeros, then the Transformer encoder runs batched with a boolean
    attention mask.
    """
    import torch

    if not audios:
        return []
    if version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported RVC version: {version}")
    if is_tpu_device(device):
        return extract_embedding_features_batch_tpu(
            model, audios, version, device, batch_size=max_batch_size
        )

    normalize = bool(getattr(model, "audio_requires_normalization", False))
    prepared = []
    for audio in audios:
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        if normalize:
            wav = torch.nn.functional.layer_norm(wav, wav.shape)
        prepared.append(wav)

    can_split_encoder = (
        hasattr(model, "feature_extractor")
        and hasattr(model, "feature_projection")
        and hasattr(model, "encoder")
    )

    # Sort by waveform length so padded batches have minimal length spread.
    order = sorted(range(len(prepared)), key=lambda idx: prepared[idx].shape[0])
    outputs = [None] * len(prepared)

    with torch.no_grad():
        pos = 0
        while pos < len(order):
            batch_indices = []
            max_len = 0
            while pos < len(order) and len(batch_indices) < max_batch_size:
                idx = order[pos]
                cand_len = prepared[idx].shape[0]
                next_max = max(max_len, cand_len)
                if batch_indices and next_max * (len(batch_indices) + 1) > max_batch_samples:
                    break
                batch_indices.append(idx)
                max_len = next_max
                pos += 1

            sub_wavs = [prepared[i] for i in batch_indices]
            same_length = all(w.shape[0] == sub_wavs[0].shape[0] for w in sub_wavs)

            if same_length:
                batch_tensor = torch.stack(sub_wavs, dim=0).to(device=device, dtype=torch.float32)
                result = extract_embedding_features(model, batch_tensor, version)
                result_np = result.float().cpu().numpy()
                for j, orig_idx in enumerate(batch_indices):
                    outputs[orig_idx] = result_np[j].copy()
            elif can_split_encoder:
                by_len = {}
                for j, wav in enumerate(sub_wavs):
                    by_len.setdefault(wav.shape[0], []).append((j, wav))

                cnn_feats = [None] * len(sub_wavs)
                feat_lens = [0] * len(sub_wavs)
                for _, group in by_len.items():
                    sub_tensor = torch.stack([w for _, w in group], dim=0).to(
                        device=device, dtype=torch.float32
                    )
                    extracted = model.feature_extractor(sub_tensor).transpose(1, 2)
                    t_len = extracted.shape[1]
                    for k, (j, _) in enumerate(group):
                        cnn_feats[j] = extracted[k]
                        feat_lens[j] = t_len

                t_max = max(feat_lens)
                feat_dim = cnn_feats[0].shape[-1]
                padded = torch.zeros(
                    (len(sub_wavs), t_max, feat_dim),
                    device=device,
                    dtype=cnn_feats[0].dtype,
                )
                any_padded = any(t < t_max for t in feat_lens)
                attention_mask = (
                    torch.zeros((len(sub_wavs), t_max), device=device, dtype=torch.bool)
                    if any_padded
                    else None
                )
                for j, feat in enumerate(cnn_feats):
                    t_len = feat_lens[j]
                    padded[j, :t_len] = feat
                    if attention_mask is not None:
                        attention_mask[j, :t_len] = True

                hidden_states = model.feature_projection(padded)
                if isinstance(hidden_states, tuple):
                    hidden_states = hidden_states[0]

                encoder_outputs = model.encoder(
                    hidden_states,
                    attention_mask=attention_mask,
                    output_hidden_states=(version == "v1"),
                    return_dict=True,
                )
                if version == "v1":
                    result = model.final_proj(encoder_outputs.hidden_states[V1_FEATURE_LAYER])
                else:
                    result = encoder_outputs.last_hidden_state
                result_np = result.float().cpu().numpy()
                for j, orig_idx in enumerate(batch_indices):
                    outputs[orig_idx] = result_np[j, : feat_lens[j]].copy()
            else:
                for orig_idx, wav in zip(batch_indices, sub_wavs):
                    tensor = wav.to(device=device, dtype=torch.float32).view(1, -1)
                    result = extract_embedding_features(model, tensor, version)
                    outputs[orig_idx] = result.squeeze(0).float().cpu().numpy()

    return outputs


def ensure_embedding_files(embedder_model, version="v2"):
    embedder_root = os.path.join(now_dir, "models", "embedders")
    rvc_contentvec_base_url = (
        "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/contentvec"
    )
    embedding_list = {
        "contentvec": os.path.join(embedder_root, "contentvec"),
        "spin-v2": os.path.join(embedder_root, "spin-v2"),
    }

    online_embedders = {
        "contentvec": f"{rvc_contentvec_base_url}/pytorch_model.bin",
        "spin-v2": "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/spin-v2/pytorch_model.bin",
    }

    config_files = {
        "contentvec": f"{rvc_contentvec_base_url}/config.json",
        "spin-v2": "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/spin-v2/config.json",
    }

    if embedder_model not in embedding_list:
        raise ValueError(f"Unsupported embedder model: {embedder_model}")
    model_path = embedding_list[embedder_model]
    bin_file = os.path.join(model_path, "pytorch_model.bin")
    json_file = os.path.join(model_path, "config.json")
    preprocessor_json_file = os.path.join(model_path, "preprocessor_config.json")
    os.makedirs(model_path, exist_ok=True)

    if embedder_model == "contentvec":
        if os.path.isfile(preprocessor_json_file):
            os.remove(preprocessor_json_file)
            print(f"Removed legacy ContentVec preprocessor config: {preprocessor_json_file}")

        checkpoint_is_valid = (
            os.path.isfile(bin_file)
            and os.path.getsize(bin_file) > 0
            and _file_sha256(bin_file) == CONTENTVEC_SHA256
        )
        if not checkpoint_is_valid:
            if os.path.exists(bin_file):
                print("ContentVec checkpoint SHA-256 mismatch; replacing it with Applio's checkpoint.")
            _download_file(
                online_embedders[embedder_model],
                bin_file,
                expected_sha256=CONTENTVEC_SHA256,
            )

        config_is_valid = (
            os.path.isfile(json_file)
            and os.path.getsize(json_file) > 0
            and _file_sha256(json_file) == CONTENTVEC_CONFIG_SHA256
        )
        if not config_is_valid:
            if os.path.exists(json_file):
                print("ContentVec config SHA-256 mismatch; replacing it with Applio's config.")
            _download_file(
                config_files[embedder_model],
                json_file,
                expected_sha256=CONTENTVEC_CONFIG_SHA256,
            )
    else:
        if not os.path.exists(bin_file):
            _download_file(online_embedders[embedder_model], bin_file)
        if not os.path.exists(json_file):
            _download_file(config_files[embedder_model], json_file)

    return model_path, preprocessor_json_file


def load_embedding(embedder_model, version="v2"):
    model_path, preprocessor_json_file = ensure_embedding_files(embedder_model, version)

    models = hubert_model_class().from_pretrained(model_path)
    if os.path.isfile(preprocessor_json_file):
        from transformers import AutoFeatureExtractor

        feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_path, local_files_only=True
        )
        models.audio_requires_normalization = bool(feature_extractor.do_normalize)
    else:
        models.audio_requires_normalization = False
    metadata = get_embedding_metadata(embedder_model, version)
    models.feature_dim = metadata["feature_dim"]
    models.feature_output = metadata["feature_output"]
    models.feature_fingerprint = metadata["feature_fingerprint"]
    return models
