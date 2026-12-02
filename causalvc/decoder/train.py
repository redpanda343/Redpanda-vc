"""Train the causal decoder as a multi-speaker base.

    uv run python -m causalvc.decoder.train --name dec-s0 --encoder runs/models/enc-la2-460/encoder.pt

Speakers: VCTK and EARS at 48 kHz, plus the harness's target voices (their
training clips only), so a checkpoint can be scored with `vcbench` directly.
Content, pitch and loudness are extracted on the GPU from each crop; the decoder
reconstructs the last part of the crop from them.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import signal
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

from causalvc.decoder.disc import Discriminators, EnergyLoss, MelLoss, SpecLoss, TiltLoss, d_loss, g_loss
from causalvc.decoder.model import FRAME, SR, CausalMel, Decoder, Source, aperiodicity, pitch_sync_loudness
from causalvc.augment import add_noise, add_silent_transients, breathiness, colour
from causalvc.decoder.model import tone as tone_of
from causalvc.decoder.model import ENV_DIMS, envelope, relative_env, settled_env_state
from causalvc.infer import CausalVC, extract_all, load_encoder
from causalvc.pitch import Rmvpe
from causalvc.progress import Progress, stop_before_training


def speaker_files(args) -> dict[str, list[str]]:
    spk: dict[str, list[str]] = {}
    for d in sorted(Path(args.vctk).glob("wav48_silence_trimmed/*")):
        files = sorted(str(p) for p in d.glob("*_mic1.flac"))
        if files:
            spk[f"vctk_{d.name}"] = files
    for d in sorted(Path(args.ears).glob("p*")):
        files = sorted(str(p) for p in d.glob("*.wav"))
        if files:
            spk[f"ears_{d.name}"] = files
    for name, t in json.loads(Path(args.manifest).read_text())["targets"].items():
        spk[name] = t["train"]
    spk.update(voice_files(args))
    spk.update(voice_files(args, getattr(args, "add_speaker", None)))  # extra base speakers, after the rest
    return spk


def generator_groups(gen: nn.Module, args) -> list[dict]:
    """AdamW parameter groups. With --src-revive K the excitation inputs of the stages at 24 kHz and above learn K times
    faster and, like every excitation input, without weight decay: in plain v4 those inputs decay to almost nothing and
    the stages build their highs from upsampler images instead of the source's harmonics."""
    wd = 0.0 if args.base_reg else 0.01
    k = float(getattr(args, "src_revive", 0.0) or 0.0)
    srcs = getattr(gen, "src", None)
    if k <= 0 or srcs is None:
        return [{"params": list(gen.parameters()), "weight_decay": wd}]
    rates = getattr(gen, "stage_rates", [])
    high = {id(p) for src, rate in zip(srcs, rates) if rate >= 24000 for p in src.parameters()}
    source = {id(p) for p in srcs.parameters()}
    if not high:
        raise SystemExit("--src-revive: this decoder has no excitation inputs at 24 kHz or above")
    params = list(gen.parameters())
    return [
        {"params": [p for p in params if id(p) in high], "weight_decay": 0.0, "lr": args.lr * k},
        {"params": [p for p in params if id(p) in source and id(p) not in high], "weight_decay": 0.0},
        {"params": [p for p in params if id(p) not in source], "weight_decay": wd},
    ]


def smooth_f0_batch(f0: torch.Tensor) -> torch.Tensor:
    """stream.smooth_f0 over a batch [B, T] (each row from a fresh state), for training on the pitch the runtime feeds."""
    cur = f0.new_zeros(f0.shape[0])
    out = []
    for i in range(f0.shape[1]):
        fi = f0[:, i]
        both = (fi > 0) & (cur > 0)
        low_w = ((145.0 - fi) / 35.0).clamp(0.0, 1.0)
        cents = 1200.0 * torch.abs(torch.log2(fi.clamp_min(1.0) / cur.clamp_min(1.0)))
        t = ((cents - 10.0) / 22.0).clamp(0.0, 1.0)
        alpha = 1.0 - low_w * (1.0 - (0.28 + 0.72 * (t * t)))
        blended = cur * (fi.clamp_min(1.0) / cur.clamp_min(1.0)) ** alpha
        cur = torch.where(fi <= 0, torch.zeros_like(fi), torch.where(both, blended, fi))
        out.append(cur)
    return torch.stack(out, dim=1) if out else f0


def voice_files(args, items: list[str] | None = None) -> dict[str, list[str]]:
    """New voices given as NAME=folder or NAME=file."""
    found: dict[str, list[str]] = {}
    for item in (args.voice if items is None else items) or []:
        name, src = item.split("=", 1)
        src = Path(src)
        files = sorted(str(p) for p in src.rglob("*") if p.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3")) if src.is_dir() else [str(src)]
        assert files, f"{name}: no audio in {src}"
        found[name] = files
    return found


EXPRESSIVE_TAGS = (
    "nonverbal_", "emo_amazement", "emo_extasy", "emo_fear", "emo_pain", "emo_anger",
    "emo_sadness", "emo_relief", "interjection_", "highpitch", "lowpitch", "whisper", "loud",
)


_UNCOMPRESSED_WAV = frozenset({"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"})


def _cache_wav48(path: str, cache_dir: Path) -> tuple[str, int, int, bool]:
    """Ensure `path` is a fast-seeking 48 kHz mono WAV on local temp storage.

    Uncompressed 48 kHz mono WAV files are used in place; compressed (.mp3/.ogg/.flac),
    stereo, or non-48 kHz files are converted once so DataLoader workers skip per-crop
    resampling and slow compressed seeking. Returns (read_path, frames, samplerate, converted).
    """
    info = sf.info(path)
    if (
        info.format == "WAV"
        and info.samplerate == SR
        and info.channels == 1
        and info.subtype in _UNCOMPRESSED_WAV
    ):
        return path, info.frames, info.samplerate, False
    src = Path(path)
    st = src.stat()
    key = hashlib.sha1(f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{key}.wav"
    if cached.is_file():
        cinfo = sf.info(cached)
        if cinfo.samplerate == SR and cinfo.channels == 1 and cinfo.frames > 0:
            return str(cached), cinfo.frames, cinfo.samplerate, False
    est_bytes = int(info.frames / max(1, info.samplerate) * SR * 4)
    if shutil.disk_usage(cache_dir).free <= est_bytes + (2 << 30):
        return path, info.frames, info.samplerate, False
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    w = torch.from_numpy(wav[:, 0])
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    part = cached.with_name(f".{cached.name}.{os.getpid()}.part")
    try:
        sf.write(str(part), w.numpy(), SR, subtype="FLOAT", format="WAV")
        part.replace(cached)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return str(cached), len(w), SR, True


class Crops(torch.utils.data.Dataset):
    """A random speaker, a random file, a random crop, resampled to 48 kHz."""

    def __init__(self, spk: dict[str, list[str]], seconds: float, steps: int, only: list[str] | None = None,
                 silence_share: float = 0.0, prefer_share: float = 0.2):
        self.names, self.spk, self.seconds, self.steps = list(spk), spk, seconds, steps
        self.silence_share = silence_share
        self.pick = [self.names.index(n) for n in only] if only else list(range(len(self.names)))
        # During base training, oversample expressive / high-pitch / whisper / laugh EARS clips so 35-1000 Hz
        # registers and non-verbal vocals are densely covered on real human recordings.
        self.expressive = {
            name: [p for p in files if any(tag in Path(p).stem for tag in EXPRESSIVE_TAGS)] if not only else []
            for name, files in spk.items()
        }
        # Optional per-file 10 ms frame masks beside the audio. FILE.avoid.npy: a crop touching one of its frames is
        # drawn again (e.g. vocal fry). FILE.prefer.npy: for `prefer_share` of crops from that file, one of its frames
        # is placed in the reconstructed window (e.g. a register the recording has little of).
        self.avoid, self.prefer, self.prefer_share = {}, {}, prefer_share
        for files in spk.values():
            for p in files:
                if Path(str(p) + ".avoid.npy").is_file():
                    self.avoid[str(p)] = np.load(str(p) + ".avoid.npy")
                if Path(str(p) + ".prefer.npy").is_file():
                    frames = np.flatnonzero(np.load(str(p) + ".prefer.npy"))
                    if len(frames):
                        self.prefer[str(p)] = frames
        self.file_meta: dict[str, tuple[int, int]] = {}
        self.read_path: dict[str, str] = {}
        self.cum_weights: dict[str, list[float]] = {}
        # Weight files by duration during voice fine-tuning so mixing long and short recordings
        # samples every second of speech evenly without slicing files on disk, and pre-convert
        # compressed or non-48 kHz files once to local 48 kHz mono WAV for fast random seeks.
        if only:
            cache_dir = Path(tempfile.gettempdir()) / "causalvc_wav48"
            converted = 0
            for s in self.pick:
                name = self.names[s]
                files = self.spk[name]
                weights: list[float] = []
                for p in files:
                    try:
                        rp, frames, sr_in, did_conv = _cache_wav48(p, cache_dir)
                        converted += int(did_conv)
                        self.read_path[p] = rp
                        self.file_meta[p] = (frames, sr_in)
                        weights.append(max(frames / max(1, sr_in), 0.05))
                    except Exception:
                        try:
                            info = sf.info(p)
                            self.file_meta[p] = (info.frames, info.samplerate)
                            weights.append(max(info.frames / max(1, info.samplerate), 0.05))
                        except Exception:
                            weights.append(1.0)
                if len(weights) > 1:
                    self.cum_weights[name] = list(itertools.accumulate(weights))
            if converted:
                print(f"cached {converted} audio file(s) as 48 kHz mono WAV in {cache_dir}", flush=True)

    def _pick_file(self, name: str, pool: list[str]) -> tuple[str, str, int, int]:
        cum = self.cum_weights.get(name) if pool is self.spk[name] else None
        path = random.choices(pool, cum_weights=cum, k=1)[0] if cum and len(cum) == len(pool) else random.choice(pool)
        rp = self.read_path.get(path, path)
        meta = self.file_meta.get(path)
        if meta is None:
            info = sf.info(rp)
            meta = (info.frames, info.samplerate)
            self.file_meta[path] = meta
        return path, rp, meta[0], meta[1]

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, _: int):
        n = int(self.seconds * SR)
        if self.silence_share > 0 and random.random() < self.silence_share:
            s = random.choice(self.pick)
            if random.random() < 0.5:
                return torch.zeros(n), s
            # Release-into-silence crop: speech that fades cleanly to exact 0 halfway through the clip.
            name = self.names[s]
            _path, rp, frames, sr_in = self._pick_file(name, self.spk[name])
            want = int(self.seconds * sr_in)
            wav, sr = sf.read(rp, start=random.randint(0, max(0, frames - want)), frames=want, dtype="float32", always_2d=True)
            wav = torch.from_numpy(wav[:, 0])
            if sr != SR:
                wav = torchaudio.functional.resample(wav, sr, SR)
            wav = torch.nn.functional.pad(wav, (max(0, n - len(wav)), 0))[:n]
            peak = wav.abs().max().clamp_min(1e-4)
            wav = wav * min(10 ** (random.uniform(-14.0, 0.0) / 20), 0.95 / peak.item())
            cut = int(n * random.uniform(0.55, 0.80))
            fade = min(int(0.020 * SR), cut)
            wav[cut - fade : cut] *= 0.5 * (1.0 + torch.cos(math.pi * torch.arange(fade) / max(1, fade)))
            wav[cut:] = 0.0
            return wav, s
        for _try in range(16):
            s = random.choice(self.pick)
            name = self.names[s]
            exp = self.expressive.get(name)
            pool = exp if exp and random.random() < 0.40 else self.spk[name]
            path, rp, frames, sr_in = self._pick_file(name, pool)
            want = int(self.seconds * sr_in)
            start = random.randint(0, max(0, frames - want))
            pref = self.prefer.get(str(path))
            if pref is not None and random.random() < self.prefer_share:  # the frame lands 0.06-0.5 s before the end
                end = int(random.choice(pref)) + random.randint(6, 50)
                start = min(max(0, (end - int(self.seconds * 100)) * sr_in // 100), max(0, frames - want))
            mask = self.avoid.get(str(path))
            if mask is not None:  # draw again (up to 20 times) while the crop touches a frame to avoid
                for _again in range(20):
                    a, b = start * 100 // sr_in, (start + want) * 100 // sr_in + 1
                    if not mask[a:b].any():
                        break
                    start = random.randint(0, max(0, frames - want))
            wav, sr = sf.read(rp, start=start, frames=want, dtype="float32", always_2d=True)
            wav = torch.from_numpy(wav[:, 0])
            if sr != SR:
                wav = torchaudio.functional.resample(wav, sr, SR)
            wav = torch.nn.functional.pad(wav, (max(0, n - len(wav)), 0))[:n]  # short clips start in silence
            if wav[-n // 3 :].pow(2).mean().sqrt() > 2e-3:  # the reconstructed part must contain sound
                break
        peak = wav.abs().max().clamp_min(1e-4)
        gain = min(10 ** (random.uniform(-24.0, 3.0) / 20), 0.99 / peak.item())
        return wav * gain, s


def detect_fmax(files: list[str]) -> float | None:
    """Effective upper frequency (Hz) of a target voice's recordings, or None when full-band 48 kHz.
    Prevents 44.1 kHz or 16 kHz-cutoff livestream recordings from distorting spectral losses above their cutoff."""
    if not files:
        return None
    sampled = random.Random(0).sample(files, min(len(files), 16))
    nyq = 24000.0
    powers = []
    win = torch.hann_window(2048)
    for path in sampled:
        try:
            info = sf.info(path)
            nyq = min(nyq, 0.475 * info.samplerate)
            want = min(info.frames, 2 * info.samplerate)
            n_cuts = 8 if len(sampled) <= 2 and info.frames > 16 * info.samplerate else 1
            for idx_c in range(n_cuts):
                start = int((info.frames - want) * (idx_c + 0.5) / n_cuts)
                w, sr = sf.read(path, start=start, frames=want, dtype="float32", always_2d=True)
                x = torch.from_numpy(w[:, 0])
                if sr != SR:
                    x = torchaudio.functional.resample(x, sr, SR)
                if len(x) >= 2048 and x.pow(2).mean().sqrt() > 2e-3:
                    powers.append(torch.stft(x, 2048, 512, window=win, return_complex=True).abs().pow(2).mean(-1))
        except Exception:
            continue
    if powers:
        S = torch.stack(powers).mean(0)
        fr = torch.arange(len(S)) * SR / 2048.0
        ref = S[(fr >= 500) & (fr < 6000)].mean().clamp_min(1e-12)
        # Detect hard codec/livestream brickwalls (e.g. MP3/AAC 16-20 kHz cutoff where power plunges <-68 dB re midband
        # and drops >18 dB below the band right beneath it), without clipping natural 48 kHz speech air.
        for hi in (16500, 18500, 20500):
            above = 10.0 * torch.log10(S[(fr >= hi) & (fr < min(23500, hi + 3000))].mean() / ref + 1e-12)
            below = 10.0 * torch.log10(S[(fr >= hi - 5500) & (fr < hi - 1500)].mean() / ref + 1e-12)
            if above < -65.0 and (below - above) > 22.0:
                nyq = min(nyq, float(hi - 500))
                break
    return round(max(15500.0, nyq), 1) if nyq < 22000.0 else None


def split_outputs(outputs, n: int):
    """The discriminators' outputs for a batch of 2n made of two halves -> the outputs of each half."""
    def part(sl):
        return [(score[sl], [f[sl] for f in fmap]) for score, fmap in outputs]

    return part(slice(0, n)), part(slice(n, None))


@torch.no_grad()
def build_bank(spk: dict[str, list[str]], enc, frames: int, dev: str, cache: Path, only: list[str] | None = None) -> torch.Tensor:
    """[speakers, frames, C] half-precision content frames of each speaker's own audio."""
    if cache.exists():
        loaded = torch.load(cache, map_location=dev)
        if loaded.shape[0] == len(spk):
            return loaded
    want = set(only) if only else None
    feat_dim = enc.head.out_features if hasattr(enc, "head") else 768
    bank = []
    for i, (name, files) in enumerate(spk.items()):
        if (want is not None and name not in want) or not files:
            bank.append(torch.zeros(frames, feat_dim, dtype=torch.float16, device=dev))
            continue
        feats, n = [], 0
        for path in random.Random(0).sample(files, len(files)):
            wav, sr = sf.read(path, dtype="float32", always_2d=True)
            w16 = torchaudio.functional.resample(torch.from_numpy(wav[: 60 * sr, 0]), sr, 16000).to(dev)
            if len(w16) < 8000:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
                feats.append(enc.encode(w16[None]).float()[0])
            n += len(feats[-1])
            if n >= frames:
                break
        if not feats:
            # Short single-file voice (<0.5s): still encode whatever audio is there.
            wav, sr = sf.read(files[0], dtype="float32", always_2d=True)
            w16 = torchaudio.functional.resample(torch.from_numpy(wav[:, 0]), sr, 16000).to(dev)
            w16 = torch.nn.functional.pad(w16, (0, max(0, 3200 - len(w16))))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev).startswith("cuda")):
                feats.append(enc.encode(w16[None]).float()[0])
        f = torch.cat(feats)
        bank.append(f.repeat(frames // len(f) + 1, 1)[:frames].half().to(dev))
        if want is None and i % 20 == 0:
            print(f"bank {i}/{len(spk)}", flush=True)
    bank = torch.stack(bank)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, cache)
    return bank


WARP_STEPS = (14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26)
_WARP_RESAMPLERS: dict[tuple[str, int, int], torchaudio.transforms.Resample] = {}


def _warp_resampler(device: torch.device, orig: int, new: int) -> torchaudio.transforms.Resample:
    key = (str(device), orig, new)
    res = _WARP_RESAMPLERS.get(key)
    if res is None:
        res = torchaudio.transforms.Resample(orig, new).to(device)
        _WARP_RESAMPLERS[key] = res
    return res


@torch.no_grad()
def warped_content(enc, wav48: torch.Tensor, frames: int, k: int | None = None) -> torch.Tensor:
    """Content of a copy whose spectrum (formants and pitch) is stretched by a random factor
    of 0.77-1.43, put back on the original frame clock. Training on it stops the decoder
    reading the voice's tone off speaker traces left in the content features, even across
    large (+10..+14 st) pitch shifts."""
    k = random.choice(WARP_STEPS) if k is None else k
    wav16 = _warp_resampler(wav48.device, 3 * k, 20)(wav48)  # to 16 kHz and warped by 20/k in one step
    wav16 = torch.nn.functional.pad(wav16, (0, (-wav16.shape[-1]) % 320))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=wav48.is_cuda):
        c = enc.encode(wav16).float()
    return torch.nn.functional.interpolate(c.transpose(1, 2), size=frames, mode="linear", align_corners=False).transpose(1, 2)


@torch.no_grad()
def training_tone(wav48: torch.Tensor, spread: float = 0.0, warp_k: int | None = None) -> torch.Tensor:
    """Per-frame tone [B, T, 2] computed from uncoloured `wav48` (and spectrally warped by `warp_k` whenever
    `warped_content` runs), so `self.tone` never acts as a shortcut around `colour()` or `perturb`."""
    frames = wav48.shape[-1] // FRAME
    if warp_k is None:
        tn = tone_of(wav48)
    else:
        warped48 = _warp_resampler(wav48.device, warp_k, 20)(wav48)
        warped48 = torch.nn.functional.pad(warped48, (0, max(0, 2 * FRAME - warped48.shape[-1])))
        tn_w = tone_of(warped48)
        tn = torch.nn.functional.interpolate(tn_w.transpose(1, 2), size=frames, mode="linear", align_corners=False).transpose(1, 2)
    if spread > 0:
        tn = tn + spread * torch.randn(wav48.shape[0], 1, 2, device=wav48.device)
    return tn


@torch.no_grad()
def training_env(src48: torch.Tensor, f0: torch.Tensor, loud: torch.Tensor, warp_k: int | None, drop: float) -> torch.Tensor:
    """Relative envelope [B, T, ENV_DIMS] of what the microphone hears (`src48`, warped by `warp_k` like the content
    when `perturb` runs), against the crop's own voiced mean as a stream holds it a few seconds in. Zeroed for a
    `drop` share of the crops."""
    frames = src48.shape[-1] // FRAME
    if warp_k is None:
        e = envelope(src48)
    else:
        w = _warp_resampler(src48.device, warp_k, 20)(src48)
        w = torch.nn.functional.pad(w, (0, max(0, 2 * FRAME - w.shape[-1])))
        e = torch.nn.functional.interpolate(envelope(w).transpose(1, 2), size=frames, mode="linear", align_corners=False).transpose(1, 2)
    t = min(e.shape[1], f0.shape[1], loud.shape[1])
    e, f, l = e[:, :t], f0[:, :t], loud[:, :t]
    rel = relative_env(e, f, l, settled_env_state(e, f, l))[0]
    if drop > 0:
        rel = rel * (torch.rand(rel.shape[0], 1, 1, device=rel.device) >= drop).to(rel.dtype)
    return rel


def _voiced_median(f0: torch.Tensor) -> torch.Tensor:
    """[B, T] -> [B]: the median pitch of each crop's voiced frames (0 for a crop without any)."""
    return torch.stack([row[row > 0].median() if (row > 0).any() else row.new_zeros(()) for row in f0])


def _relative_crop(e: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    """An envelope [n, T, D] minus its mean over the active frames `act` [n, T] (the crop's own voice)."""
    w = act[..., None].to(e.dtype)
    return e - (e * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0)


XSPK_RATIO = (0.75, 1.35)  # pitch ratios of the pairs: both conversions stay in a natural register
XSPK_SMOOTH = 9  # frames: per-frame envelopes carry harmonic-sampling noise; gestures last longer
XSPK_CREAK = 0.7  # frames below this share of the crop's voiced median pitch (creak) weigh 1, other voiced 0.2


def _smooth(e: torch.Tensor, k: int = XSPK_SMOOTH) -> torch.Tensor:
    """[n, T, D] -> a k-frame moving average along T (same length)."""
    x = e.transpose(1, 2)
    x = F.avg_pool1d(F.pad(x, (k // 2, k - 1 - k // 2), mode="replicate"), k, stride=1)
    return x.transpose(1, 2)


def cross_speaker_loss(gen, teacher, disc, args, amp, content, f0, loud, s, tn, v_in, env, breath, clean, lo, hi, sl):
    """Up to --xspk-items crops converted into another speaker of the batch with a similar register (pitch scaled
    by the median ratio, brightness moved to that speaker's), with the source's relative envelope as input, against
    the same crops rebuilt as their own speaker by `teacher` (the model as the run started) at the very same pitch
    and brightness. The loss is the difference of the two outputs' relative envelopes (each against its own crop
    mean, smoothed): what the target speaker's habits take away from the tract's movement, with the effects of
    the pitch itself cancelled. Creak frames (pitch well below the crop's median) count five times as much.

    Training otherwise only rebuilds each speaker as themselves, where content and speaker already explain the
    tract's movement; at conversion the target's habits win (creak loses its tightening).
    Returns (envelope loss, adversarial loss on the converted crops, share of creak frames), or Nones."""
    med = _voiced_median(f0)
    pairs = []
    for i in range(s.shape[0]):
        if env[i].abs().sum() == 0 or med[i] <= 0:  # input dropped, or nothing voiced
            continue
        ratio = med / med[i]
        ok = ((s != s[i]) & (med > 0) & (ratio >= XSPK_RATIO[0]) & (ratio <= XSPK_RATIO[1])).nonzero().flatten()
        if len(ok):
            pairs.append((i, ok[torch.randint(len(ok), ()).item()].item()))
        if len(pairs) == args.xspk_items:
            break
    if not pairs:
        return None, None, 0.0
    idx = torch.tensor([i for i, _ in pairs], device=s.device)
    tgt = torch.tensor([j for _, j in pairs], device=s.device)
    f0_c = f0[idx] * (med[tgt] / med[idx])[:, None]
    if tn is None:
        tn_c = None
    else:  # the source's brightness moves, around the target's voiced average
        t = min(tn.shape[1], f0.shape[1])
        vw = (f0[:, :t] > 0).to(tn.dtype)[..., None]
        vmean = (tn[:, :t] * vw).sum(1, keepdim=True) / vw.sum(1, keepdim=True).clamp_min(1.0)
        tn_c = tn[idx] - vmean[idx] + vmean[tgt]
    v_c = None if v_in is None else v_in[idx]
    ap = None if breath is None else breath[idx]

    def convert(model, speakers):
        with amp():
            h, g = model.features(content[idx], f0_c, loud[idx], speakers, None, tn_c, voicing=v_c, env=env[idx])
        th = h.shape[-1]
        exc = model.source(f0_c[:, :th], voicing=None if v_c is None else v_c[:, :th], ap=ap)
        reg = (model.register_vec(f0_c[:, lo : hi + sl], None if v_c is None else v_c[:, lo : hi + sl])
               if model.reg_cond is not None else None)
        with amp():
            y = model.generate(h[..., lo : hi + sl], g, exc[..., (lo - sl) * FRAME : (hi + sl) * FRAME], reg=reg, hist=bool(sl))
        return y[..., : (hi - lo) * FRAME].float()

    y = convert(gen, s[tgt])
    with torch.no_grad():
        ref = convert(teacher, s[idx])
    e_out, e_ref = envelope(y[:, 0]), envelope(ref[:, 0])
    with torch.no_grad():
        t = min(e_out.shape[1], e_ref.shape[1])
        f = f0[idx, lo : lo + t]
        audible = clean[idx, lo * FRAME : (lo + t) * FRAME].unflatten(1, (t, FRAME)).pow(2).mean(-1).sqrt() > 3e-4
        act = (f > 0) & (loud[idx, lo : lo + t] > -55.0) & audible
        creak = act & (f < XSPK_CREAK * med[idx][:, None])
        w = act.float() * torch.where(creak, 1.0, 0.2)
        target = _smooth(_relative_crop(e_ref[:, :t], act))
    if not act.any():
        return None, None, 0.0
    diff = (_smooth(_relative_crop(e_out[:, :t], act)) - target).abs().mean(-1)
    loss = (diff * w).sum() / w.sum()
    with amp():
        adv = sum(((1 - score.float()) ** 2).mean() for score, _ in disc(y))
    return loss, adv, (creak.sum() / act.sum()).item()


def looked_up(content: torch.Tensor, bank: torch.Tensor, s: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Blend each content frame with its nearest frames from the same speaker's bank,
    at a random strength per item, so the decoder trains on what conversion feeds it."""
    b = bank[s].float()  # [B, N, C]
    sim = torch.nn.functional.normalize(content, dim=-1) @ torch.nn.functional.normalize(b, dim=-1).transpose(1, 2)
    sim = sim.masked_fill(sim > 0.995, -1.0)  # not the very same frame, when the crop is in the bank
    top, idx = sim.topk(k, dim=-1)  # [B, T, k]
    w = torch.softmax(top / 0.05, dim=-1)
    near = (torch.gather(b[:, None].expand(-1, content.shape[1], -1, -1), 2, idx[..., None].expand(-1, -1, -1, b.shape[-1])) * w[..., None]).sum(2)
    r = torch.rand(len(s), 1, 1, device=content.device)
    r = torch.where(r < 0.25, torch.zeros_like(r), 0.4 + 0.6 * (r - 0.25) / 0.75)  # a quarter untouched, the rest 0.4-1.0
    return (1 - r) * content + r * near


@torch.no_grad()
def write_samples(path: Path, out: Path, pairs: list[tuple[str, str, int]], device: str) -> None:
    vc = CausalVC(str(path), device)
    out.mkdir(parents=True, exist_ok=True)
    for wav_path, target, semitones in pairs:
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        x = torchaudio.functional.resample(torch.from_numpy(wav[:, 0]), sr, SR)
        y = vc.convert(x, target, semitones)
        sf.write(str(out / f"{Path(wav_path).stem}__{target}.wav"), y.cpu().numpy(), SR, subtype="PCM_16")


def _quiet_worker(_: int) -> None:
    torch.set_num_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is handled by the main process, which saves first


def _seeded_worker(_: int) -> None:
    _quiet_worker(_)
    random.seed(torch.initial_seed() % (2**32))


#: Bands of the breath penalty (--aper); --breath-from picks the lowest.
BREATH_BANDS = ((1000.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 16000.0))


def breath_edges(from_hz: float) -> tuple[float, ...]:
    """Band edges of the breath penalty from `from_hz` up (one of BREATH_BANDS' lower edges)."""
    bands = [b for b in BREATH_BANDS if b[0] >= from_hz]
    assert bands and bands[0][0] == from_hz, f"--breath-from must be one of {[b[0] for b in BREATH_BANDS]}"
    return tuple(b[0] for b in bands) + (bands[-1][1],)


def h_smooth_penalty(h: torch.Tensor, f0: torch.Tensor, loud: torch.Tensor) -> torch.Tensor:
    """Frame-to-frame wobble of the hidden sequence h [B, D, T] on steady voiced frames (three voiced frames in a row,
    loudness within 3 dB and pitch within 3 % from one to the next): the second difference h_t - 2 h_{t-1} + h_{t-2},
    which passes 20-50 Hz flutter and hardly any slow (< 10 Hz) movement, squared and divided by each channel's
    variance over those same steady frames: scaling h can't lower it, nor can swinging h wider elsewhere (dividing by
    the whole crop's variance let a build do exactly that). Pass only the frames that are synthesised. Held vowels converted from another voice are
    heard as rougher than the target's own recordings; nothing in reconstruction asks for less of this."""
    h = h.float()
    t = h.shape[-1]
    f, lo = f0[:, :t].float(), loud[:, :t].float()
    v = f > 0
    near = lambda a, b: ((lo[:, a:t - 2 + a] - lo[:, b:t - 2 + b]).abs() < 3.0) & (  # noqa: E731
        (f[:, a:t - 2 + a] / f[:, b:t - 2 + b].clamp_min(1.0) - 1.0).abs() < 0.03)
    steady = v[:, 2:] & v[:, 1:-1] & v[:, :-2] & near(2, 1) & near(1, 0)
    d2 = h[..., 2:] - 2.0 * h[..., 1:-1] + h[..., :-2]
    w = steady.float()[:, None]  # [B, 1, T - 2]
    n = w.sum(-1, keepdim=True).clamp_min(1.0)
    mid = h[..., 1:-1]
    mean = (mid * w).sum(-1, keepdim=True) / n
    var = ((mid - mean).pow(2) * w).sum(-1, keepdim=True) / n
    e = (d2.pow(2) / var.clamp_min(1e-6)).mean(1)  # [B, T - 2]
    w = w[:, 0] * (n[:, 0] >= 3.0)  # a crop with under 3 steady frames has no variance to speak of
    return (e * w).sum() / w.sum().clamp_min(1.0)


def flat_pitch(f0: torch.Tensor, share: float, span: int = 5) -> torch.Tensor:
    """[B, T] -> [B, T] 1.0 where the pitch over the `span` frames around a frame is voiced throughout and moves
    by less than `share` of itself (max - min), else 0.0. Edges repeat the end frames."""
    pad = F.pad(f0[:, None].float(), (span // 2, span // 2), mode="replicate")
    hi = F.max_pool1d(pad, span, 1)[:, 0]
    lo = -F.max_pool1d(-pad, span, 1)[:, 0]
    return ((lo > 0) & (hi - lo < share * f0.float().clamp_min(1.0))).float()


def breath_penalty(fake: torch.Tensor, again: torch.Tensor, ap_t: torch.Tensor, weight: torch.Tensor,
                   edges: tuple[float, ...]) -> torch.Tensor:
    """How much more regular than the target the output is, per band: fake and again [B, T * FRAME] are the
    same frames rendered with fresh noise, ap_t [B, T, bands] the target's own aperiodicity in those bands
    (`aperiodicity(..., edges=edges)`), weight [B, T] the frames that count. Two draws of a signal whose
    noise share is ap correlate by about 1 - ap, so only per-frame correlation above that is penalised
    (squared): harmonics may stay, and output noisier than the target costs nothing. Summed over bands."""
    n = fake.shape[-1]
    fr = torch.fft.rfftfreq(n, 1.0 / SR, device=fake.device)
    spec_a, spec_b = torch.fft.rfft(fake.float(), dim=-1), torch.fft.rfft(again.float(), dim=-1)
    total = fake.new_zeros((), dtype=torch.float32)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        keep = ((fr >= lo) & (fr < hi)).float()
        a, b = (torch.fft.irfft(s * keep, n=n, dim=-1).unflatten(1, (-1, FRAME)) for s in (spec_a, spec_b))
        a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
        corr = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-5)
        excess = torch.relu(corr - (1.0 - ap_t[..., i]))
        total = total + (excess.pow(2) * weight).sum() / weight.sum().clamp_min(1.0)
    return total


def breath_cap(fake: torch.Tensor, again: torch.Tensor, real: torch.Tensor, f0: torch.Tensor, weight: torch.Tensor,
               edges: tuple[float, ...], margin: float = 0.05, span: int = 5) -> torch.Tensor:
    """How much noisier than the target the output is, per band (the other side of `breath_penalty`, which
    lets output be as noisy as it likes: the 4-8 kHz band overshot the target, 0.8 against 0.6). fake, again
    and real [B, T * FRAME]: two draws of the output and the target over the same frames, f0 [B, T] theirs,
    weight [B, T] the frames that count. The output's aperiodicity (both draws averaged) and the target's are
    each averaged over `span` frames, weighted, so the per-frame estimates settle while a 50 ms consonant
    still stands apart from its vowel; only the excess over `margin` is penalised (squared). Summed over bands."""
    ap_o = 0.5 * (aperiodicity(fake, f0, edges=edges, clamp=False) + aperiodicity(again, f0, edges=edges, clamp=False))
    with torch.no_grad():
        ap_t = aperiodicity(real, f0, edges=edges)
    t = min(ap_o.shape[1], ap_t.shape[1], weight.shape[1])
    w = weight[:, :t, None].float()

    def smooth(x: torch.Tensor) -> torch.Tensor:
        num = F.avg_pool1d((x[:, :t] * w).transpose(1, 2), span, 1, span // 2, count_include_pad=False)
        den = F.avg_pool1d(w.transpose(1, 2), span, 1, span // 2, count_include_pad=False)
        return (num / den.clamp_min(1e-6)).transpose(1, 2)

    excess = torch.relu(smooth(ap_o) - smooth(ap_t) - margin)
    return (excess.pow(2) * w).sum() / w.sum().clamp_min(1.0)


def breath_inputs(old: torch.Tensor, shape: torch.Size, base: int, old_edges: tuple[float, ...],
                  new_edges: tuple[float, ...]) -> torch.Tensor:
    """An excitation conv's weight [out, in, k] carried over to other breath bands. The first `base` inputs
    (harmonics, voicing, harmonic bands) are copied. Each new band inside an old one takes that band's
    fixed-level weight, scaled by the square root of its share of the old width (each band's noise has unit
    variance, so together the new bands hand on the same noise level); a band that matches an old one exactly
    also keeps its aperiodicity-scaled weight. The rest start at zero: 0-1 kHz loses its fixed breath noise,
    and the 1-2 and 2-4 kHz breathiness, which the old input could not see, starts silent."""
    w = old.new_zeros(shape)
    w[:, :base] = old[:, :base]
    n_old, n_new = len(old_edges) - 1, len(new_edges) - 1
    for j, (lo, hi) in enumerate(zip(new_edges[:-1], new_edges[1:])):
        for i, (a, b) in enumerate(zip(old_edges[:-1], old_edges[1:])):
            if a <= lo and hi <= b:
                w[:, base + j] = old[:, base + i] * math.sqrt((hi - lo) / (b - a))
                if (a, b) == (lo, hi):
                    w[:, base + n_new + j] = old[:, base + n_old + i]
                break
    return w


def own_key(key: str, own: dict) -> str:
    """A base's tensor name as this decoder calls it: a plain Snake (pre_acts.N.a / post_act.a) that
    --aa-filter 3/4 wraps in its oversampling filters is pre_acts.N.act.a / post_act.act.a."""
    if key not in own and key.startswith(("pre_acts.", "post_act.")):
        head, _, leaf = key.rpartition(".")
        if f"{head}.act.{leaf}" in own:
            return f"{head}.act.{leaf}"
    return key


def vocoder_arch_changed(old_cfg: dict, new_cfg: dict) -> bool:
    """Whether the waveform upsampler/activation backbone changed (e.g. LeakyReLU -> SnakeBeta/SiLU or stage rates),
    in which case --init transfers the trained speaker/conditioning front-end while starting the vocoder + D clean."""
    old_rates = tuple(old_cfg.get("rates", (10, 6, 4, 2)))
    new_rates = tuple(new_cfg.get("rates", (10, 6, 4, 2)))
    return (
        bool(old_cfg.get("snake", False)) != bool(new_cfg.get("snake", False))
        or bool(old_cfg.get("silu", False)) != bool(new_cfg.get("silu", False))
        or old_rates != new_rates
        or old_cfg.get("vocoder", "hifigan") != new_cfg.get("vocoder", "hifigan")
        or any(old_cfg.get(k) != new_cfg.get(k) for k in ("spec_ch", "spec_blocks", "spec_sr", "spec_lifter_ms"))
    )


def main(on_save=None, *, stop_file=None, default_base_reg=0.0) -> None:
    """on_save(step, path) is called after each checkpoint of a voice build with that checkpoint's own decoder file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--vctk", default="data/raw/vctk")
    ap.add_argument("--ears", default="data/raw/ears")
    ap.add_argument("--manifest", default="data/eval/manifest.json")
    ap.add_argument("--out", default="runs/models")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=300000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=2.0, help="crop fed to the encoder")
    ap.add_argument("--prefer-share", type=float, default=0.2,
                    help="share of crops centred on frames marked in FILE.prefer.npy beside the audio (no file: no effect)")
    ap.add_argument("--segment", type=int, default=48, help="100 Hz frames reconstructed per crop")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--channels", type=int, default=384)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--rates", type=int, nargs="+", default=[10, 6, 4, 2], help="upsampling factors multiplying to 480 (e.g. 12 10 2 2)")
    ap.add_argument("--antialias", action="store_true", help="causal low-pass anti-imaging on upsamplers and 2x oversampled activations")
    ap.add_argument("--snake", action="store_true", help="periodic C^inf SnakeBeta activations instead of LeakyReLU")
    ap.add_argument("--silu", action="store_true", help="smooth non-periodic C^inf SiLU activations (fast native cuDNN on Windows, zero metallic overtones)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", help="another run's last.pt to start from (fine-tuning); the step count restarts")
    ap.add_argument("--disc", type=int, default=1, help="1: magnitude spectrogram discriminators; 2: banded complex ones; 3: +longer 48 kHz periods")
    ap.add_argument("--d-warmup", type=int, default=0, help="steps that train only the discriminators (new ones on a trained generator)")
    ap.add_argument("--bands", type=int, default=0, help="4: add band-summed harmonics up to Nyquist to the excitation")
    ap.add_argument("--glide", action="store_true", help="excitation pitch slides between frames instead of stepping")
    ap.add_argument("--glide-next", action="store_true", help="excitation pitch slides from each frame's value to the next one's (correctly timed)")
    ap.add_argument("--lookahead", type=int, default=0, help="100 Hz frames of future input the decoder sees")
    ap.add_argument("--mel-cond", action="store_true", help="diagnostic: also feed the target's own mel (copy-synthesis ceiling)")
    ap.add_argument("--index-bank", type=int, default=0, help="content frames kept per speaker; >0 trains on looked-up content as conversion does")
    ap.add_argument("--stft-loss", type=float, default=0.0, help="weight of a linear-frequency log-STFT loss (resolves high harmonics)")
    ap.add_argument("--exc", default="full", choices=["full", "bandlimit", "fundamental", "multirate"], help="which excitation partials each decoder stage is fed")
    ap.add_argument("--smooth-in", default="", help="letters: c interpolate content, p blend pitch buckets, h average hidden frames, g the same on steady voiced frames only (causalvc.decoder.model.gate_hidden)")
    ap.add_argument("--only", nargs="+", help="train on these speakers only; the speaker table is kept")
    ap.add_argument("--rel-env", type=float, default=None, help="also give the decoder the input's spectral envelope relative "
                    "to its own running mean (decoder.model.relative_env), so it follows the tract moving (a throat tightening "
                    "in creak) that the target's own habits otherwise override; the value is the share of crops (0-1) where it "
                    "is zeroed, so the decoder still renders well when the input holds still")
    ap.add_argument("--perturb", type=float, default=0.0, help="share of steps whose content comes from a spectrally warped copy of the crop")
    ap.add_argument("--energy-loss", type=float, default=0.0, help="weight of a loss on each band's segment-averaged power (long-term tone)")
    ap.add_argument("--tilt-loss", type=float, default=0.0, help="weight of a loss on each voiced frame's spectral balance (fundamental and bands up to 8 kHz against the frame total): holds vowels' tilt, which --energy-loss only holds on average")
    ap.add_argument("--h-smooth", type=float, default=0.0, help="weight of a penalty on frame-to-frame wobble of the hidden "
                    "features on steady held vowels (h_smooth_penalty), ramped in over 500 steps: smoother vowels than the recordings")
    ap.add_argument("--ps-loudness", action="store_true", help="condition on pitch-synchronous loudness (whole glottal cycles), "
                    "as conversion does, instead of a plain 10 ms RMS")
    ap.add_argument("--decorr", type=float, default=0.0, help="weight of a loss that makes unvoiced output depend on the random noise input (breaths, whispers, sibilants)")
    ap.add_argument("--noise-aug", type=float, default=0.0, help="experimental: share of examples whose input gets background noise, clicks, snaps or thumps "
                    "while the target stays clean (some are noise alone with a silent target), so non-voice sounds come out quiet")
    ap.add_argument("--colour-aug", type=float, default=0.0, help="share of examples whose input gets a random microphone colour "
                    "(tone curve, treble shelf, breath, low-pass, room) while the target stays clean, so the voice does not depend on the microphone")
    ap.add_argument("--breath-aug", type=float, default=0.0, help="share of examples whose voicing is made breathier or cleaner "
                    "on the input while the target stays as it is, so the voice's own breathiness comes from the voice, not the speaker")
    ap.add_argument("--bf16", action="store_true", help="run the decoder and discriminators in bfloat16, about 1.5x faster at the same "
                    "quality; the excitation, spectrograms and spectral losses stay in full precision. GPUs without native "
                    "bfloat16 train in full precision")
    ap.add_argument("--ema", type=float, default=0.0, help="keep a moving average of the decoder's weights with this decay per step "
                    "(the training window uses 0.999) and save that: it is smoother than the weights of any one step. "
                    "The average starts short and lengthens to 1/(1-decay) steps, so early checkpoints do not lag")
    ap.add_argument("--tone", type=float, default=0.0, help="experimental: also tell the decoder each frame's brightness and vowel openness; "
                    "the value is the spread (dB) of a random per-crop offset that hides the source's own overall tone")
    ap.add_argument("--expressive", action="store_true", help="continuous voicing confidence (0..1), 32-1400 Hz log-F0 register conditioning, and silence/click floor training")
    ap.add_argument("--silence-share", type=float, default=-1.0, help="share of crops that are digital silence or fade-to-silence (default: 0.06 with --expressive, else 0)")
    ap.add_argument("--aa-filter", type=int, default=1, help="2: anti-aliasing filters with 50-70 dB of attenuation (default 1: ~35 dB); "
                    "3: also oversample the activation before each audio-rate upsampler; 4: also oversample the final 48 kHz ResBlocks "
                    "and post-activation. Fixed filters only, so a checkpoint trained with a lower level can continue with a higher one")
    ap.add_argument("--aa-ups-only", action="store_true", help="with --antialias --aa-filter 2: low-pass only the audio-rate upsamplers "
                    "(ups[1..3]), leaving ResBlocks un-oversampled to avoid residual skip-delay phase smearing")
    ap.add_argument("--aa-res-min-hz", type=int, default=0, help="with --antialias --aa-filter 2: minimum post-upsampler stage sample rate "
                    "(Hz, e.g. 24000) at which ResBlocks use 2x oversampled activations; lower-rate stages stay un-oversampled")
    ap.add_argument("--vocoder", choices=("hifigan", "spec"), default="hifigan", help="spec: Wavehax-style vocoder on the excitation's "
                    "complex spectrogram (causal 2D ConvNeXt, overlap-add output): no upsampling, so no aliasing; a stream emits 10 ms later")
    ap.add_argument("--spec-ch", type=int, default=64, help="with --vocoder spec: channels of the 2D blocks")
    ap.add_argument("--spec-blocks", type=int, default=8, help="with --vocoder spec: number of 2D ConvNeXt blocks")
    ap.add_argument("--spec-lifter-ms", type=float, default=0.0, help="with --vocoder spec: limit every frame's "
                    "filter to +-this many ms (smooth across frequency) so it cannot wrap around its window; 0 = off")
    ap.add_argument("--lr-warmup", type=int, default=0, help="steps of linear learning-rate warm-up (new layers)")
    ap.add_argument("--xspk", type=float, default=0.0,
                    help="cross-speaker envelope loss: convert a few crops into another speaker of the batch (at that "
                         "speaker's pitch and brightness) and ask the output's relative envelope (the tract moving, "
                         "e.g. tightening in creak) to follow the source's; needs --rel-env")
    ap.add_argument("--xspk-items", type=int, default=4, help="crops per batch converted for --xspk")
    ap.add_argument("--xspk-adv", type=float, default=0.3,
                    help="adversarial weight on those converted crops (the discriminators never train on them)")
    ap.add_argument("--lr-end", type=float, default=None,
                    help="decay the learning rate linearly to this fraction of --lr by the last step (fine-tunes)")
    ap.add_argument("--spec-minphase-ms", type=float, default=0.0, help="with --vocoder spec: give every frame's "
                    "filter minimum phase (rings only after each pulse), tapered over this many ms; 0 = off. Keeps the "
                    "weights, so it can be switched on when fine-tuning a base")
    ap.add_argument("--spec-causal-ms", type=float, default=0.0, help="with --vocoder spec: keep only lags 0..this "
                    "many ms of every frame's filter (nothing before each pulse; its own sign and phase kept); 0 = off. "
                    "An alternative to --spec-minphase-ms; keeps the weights")
    ap.add_argument("--spec-sr", type=int, choices=(24000, 32000, 48000), default=48000, help="with --vocoder spec: the rate it works "
                    "at (output resampled to 48 kHz, empty above half of it; the target is cut there too)")
    ap.add_argument("--aa-ups-min-hz", type=int, default=0, help="with --aa-ups-only: low-pass only the upsamplers whose output "
                    "rate is at least this (48000: ups[3] alone, cutoff 11.4 kHz, above the voice band)")
    ap.add_argument("--aa-ups-keep-hz", type=int, default=0, help="with --aa-ups-only: each low-passed upsampler passes "
                    "at least up to this (5700: the 6 -> 24 kHz one keeps F3/F4 and blocks only the 6-12 kHz images)")
    ap.add_argument("--seed", type=int, default=None, help="optional RNG seed for deterministic crop order in controlled A/B runs")
    ap.add_argument("--soft-act", type=float, default=0.0, help="smooth C^inf LeakyReLU sharpness beta (e.g. 2.0): strictly monotonic "
                    "(no periodic overtones), native PyTorch/cuDNN on Windows, and weight-compatible with v4")
    ap.add_argument("--aper", action="store_true", help="experimental: breath-noise channels per band, as noisy as the input is there "
                    "(fixes metallic highs); from a base without them, the new inputs start at zero")
    ap.add_argument("--breath-from", type=float, default=4000.0, help="with --aper: the lowest band (Hz: 1000, 2000, "
                    "4000 or 8000) where vowels may be no more regular than the target; below 4000 it also works on the "
                    "buzz in 1-4 kHz")
    ap.add_argument("--breath-bands", choices=("coarse", "fine", "high"), default="coarse", help="with --aper: the breath channels' "
                    "bands. coarse: 0-4, 4-8, 8-16, 16-24 kHz; fine: 1-2, 2-4, 4-8, 8-16, 16-24 kHz; "
                    "high: 4-8, 8-16, 16-24 kHz (keeps 1-4 kHz harmonics intact on vocal fry and large pitch shifts)")
    ap.add_argument("--crossfade", action="store_true", help="with --aper: where the input is breathy, also turn the "
                    "harmonics down in that band (by a learned depth that starts at 0)")
    ap.add_argument("--steady-breath", action="store_true", help="with --aper: the breath channels stay at a fixed "
                    "level (the voice's own breathiness, which the decoder learns) and never follow the input's "
                    "aperiodicity; gives --vowel-breath fresh noise to draw on without input-driven dirt")
    ap.add_argument("--breath-flat", type=float, default=0.0, help="with --vowel-breath or --aper: ask only vowels whose pitch "
                    "moves less than this share over 5 frames (e.g. 0.015) for breath. On a glide the target's measured "
                    "aperiodicity reads the smeared harmonics as noise (4-8 kHz: 0.73 against 0.51 on steady pitch), while "
                    "two renders of the output glide together; 0 = every vowel")
    ap.add_argument("--breath-cap", type=float, default=0.0, help="with --aper and --decorr: weight of a loss that keeps the "
                    "output no noisier than the target in the --breath-from bands")
    ap.add_argument("--vowel-breath", action="store_true", help="with --decorr: ask vowels for fresh noise per band from "
                    "--breath-from up, as --aper does, but without breath channels (the spectrogram vocoder shapes its own "
                    "noise channel per bin)")
    ap.add_argument("--base-reg", type=float, help="L2-SP weight anchoring shared layers toward --init during single-voice builds so laughs, whispers and extreme registers do not drift")
    ap.add_argument("--smooth-f0", action="store_true", help="train on the runtime's smoothed pitch (stream.smooth_f0)")
    ap.add_argument("--src-revive", type=float, default=0.0, help="experimental: the 24/48 kHz stages' excitation inputs "
                    "learn this many times faster, and no excitation input has weight decay (0: off)")
    ap.add_argument("--add-speaker", nargs="+", help="NAME=folder-or-file: extra speakers for a base run, trained with all the others")
    ap.add_argument("--voice", nargs="+", help="NAME=folder-or-file: new voices added to the base's speaker table (use with --init and --only)")
    args = ap.parse_args()
    if args.breath_cap and not ((args.aper or args.vowel_breath) and args.decorr):
        ap.error("--breath-cap needs --aper or --vowel-breath, and --decorr")
    if args.vowel_breath and not args.decorr:
        ap.error("--vowel-breath needs --decorr")
    if args.crossfade and not args.aper:
        ap.error("--crossfade needs --aper")
    if args.aa_ups_keep_hz < 0 or (args.aa_ups_keep_hz and not args.aa_ups_only):
        ap.error("--aa-ups-keep-hz needs --aa-ups-only")
    if args.steady_breath and (not args.aper or args.crossfade):
        ap.error("--steady-breath needs --aper, and not --crossfade")
    if args.aa_ups_only and not (args.antialias and args.aa_filter == 2):
        ap.error("--aa-ups-only needs --antialias --aa-filter 2")
    if args.aa_res_min_hz < 0 or (args.aa_res_min_hz and not (args.antialias and args.aa_filter == 2)):
        ap.error("--aa-res-min-hz needs --antialias --aa-filter 2")
    if args.aa_ups_min_hz and not args.aa_ups_only:
        ap.error("--aa-ups-min-hz needs --aa-ups-only")
    if args.aa_ups_only and args.aa_res_min_hz > 0:
        ap.error("--aa-ups-only and --aa-res-min-hz are mutually exclusive")
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = args.device
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    stop_file = stop_file if stop_file is not None else out / "stop"
    if stop_before_training(stop_file):
        return
    args_path = out / "args.json"
    last = out / "last.pt"
    if args.resume and args.only and last.is_file():
        try:
            previous = json.loads(args_path.read_text())
            if args.init is None:
                args.init = previous["init"]
            if args.base_reg is None:
                args.base_reg = previous["base_reg"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            ap.error(f"cannot resume without the saved training settings in {args_path}: {error}")
    if args.base_reg is None:
        args.base_reg = default_base_reg
    if args.base_reg > 0 and args.only and not (args.init and Path(args.init).is_file()):
        ap.error("base regularization requires the original base checkpoint (--init)")
    args_partial = args_path.with_suffix(".json.part")
    args_partial.write_text(json.dumps(vars(args), indent=1))
    args_partial.replace(args_path)
    if args.voice and (args.init or args.resume):
        # Building a voice needs only its own audio: the base's speaker list comes from the checkpoint,
        # so the datasets the base was trained on do not have to be on this machine.
        source = last if args.resume and last.exists() else args.init
        spk = {name: [] for name in torch.load(source, map_location="cpu")["speakers"]}
        spk.update(voice_files(args))
    else:
        spk = speaker_files(args)
    print(f"{len(spk)} speakers, {sum(map(len, spk.values()))} files", flush=True)
    sample_pairs = []  # a few conversions to listen to while a base trains
    if not args.voice and Path(args.manifest).is_file():
        manifest = json.loads(Path(args.manifest).read_text())
        by_id = {s["id"]: s["wav"] for s in manifest["sources"]}
        for target in list(manifest["targets"])[-1:] + list(manifest["targets"])[:1]:
            for p in [p for p in manifest["pairs"] if p["target"] == target][::23][:2]:
                sample_pairs.append((by_id[p["source_id"]], target, p["semitones"]))

    enc, rmvpe = load_encoder(args.encoder, dev), Rmvpe(dev)
    k = enc.lookahead if hasattr(enc, "lookahead") else 2
    content_hz = 100 if getattr(enc, "hop", 320) == 160 else 50
    f_max = None
    if args.only:
        target_audio = [p for n in args.only for p in spk.get(n, [])]
        f_max = detect_fmax(target_audio)
        if f_max is not None:
            print(f"target audio bandwidth ~{f_max / 1000:.1f} kHz: capping spectral losses there", flush=True)
    if args.vocoder == "spec" and args.spec_sr < 48000:  # the output is empty above the vocoder's Nyquist
        f_max = min(f_max or 24000.0, 0.475 * args.spec_sr)
        print(f"spectrogram vocoder at {args.spec_sr} Hz: target cut and spectral losses capped at {f_max / 1000:.1f} kHz", flush=True)
    cfg = {
        "channels": args.channels,
        "dim": args.dim,
        "bands": args.bands,
        "glide": "next" if args.glide_next else args.glide,
        "lookahead": args.lookahead,
        "mel_cond": args.mel_cond,
        "exc": args.exc,
        "smooth_in": args.smooth_in,
        **(({"rates": list(args.rates)}) if list(args.rates) != [10, 6, 4, 2] else {}),
        **(({"antialias": True}) if args.antialias else {}),
        **(({"snake": True}) if args.snake else {}),
        **(({"silu": True}) if args.silu else {}),
        **(({"content_hz": 100}) if content_hz == 100 else {}),
        **(({"tone": 2}) if args.tone else {}),
        **(({"rel_env": ENV_DIMS}) if args.rel_env is not None else {}),
        **(({"expressive": True}) if args.expressive else {}),
        **(({"aper": 4, "causal_aper": True}) if args.aper and args.breath_bands == "coarse" else {}),
        **(({"aper": len(Source.FINE_BREATH_EDGES) - 1, "breath_edges": list(Source.FINE_BREATH_EDGES), "causal_aper": True})
           if args.aper and args.breath_bands == "fine" else {}),
        **(({"aper": len(Source.HIGH_BREATH_EDGES) - 1, "breath_edges": list(Source.HIGH_BREATH_EDGES), "causal_aper": True})
           if args.aper and args.breath_bands == "high" else {}),
        **(({"crossfade": True}) if args.aper and args.crossfade else {}),
        **(({"steady_breath": True}) if args.steady_breath else {}),
        **(({"aa_filter": args.aa_filter}) if args.aa_filter != 1 else {}),
        **(({"aa_ups_only": True}) if args.aa_ups_only else {}),
        **(({"aa_res_min_hz": args.aa_res_min_hz}) if args.aa_res_min_hz else {}),
        **(({"aa_ups_min_hz": args.aa_ups_min_hz}) if args.aa_ups_min_hz else {}),
        **(({"aa_ups_keep_hz": args.aa_ups_keep_hz}) if args.aa_ups_keep_hz else {}),
        **(({"vocoder": "spec", "spec_ch": args.spec_ch, "spec_blocks": args.spec_blocks, "spec_sr": args.spec_sr,
                **({"spec_lifter_ms": args.spec_lifter_ms} if args.spec_lifter_ms else {}),
                **({"spec_minphase_ms": args.spec_minphase_ms} if args.spec_minphase_ms else {}),
                **({"spec_causal_ms": args.spec_causal_ms} if args.spec_causal_ms else {})}) if args.vocoder == "spec" else {}),
        **(({"soft_act": args.soft_act}) if args.soft_act else {}),
    }
    gen, disc, mel_loss = Decoder(len(spk), **cfg).to(dev), Discriminators(args.disc).to(dev), MelLoss(f_max=f_max).to(dev)
    print(f"generator {sum(p.numel() for p in gen.parameters()) / 1e6:.1f}M params", flush=True)
    use_fused = "cuda" in str(dev) and torch.cuda.is_available() and not torch.cuda.get_device_name(dev).endswith("[ZLUDA]")
    try:
        opt_g = torch.optim.AdamW(generator_groups(gen, args), args.lr, betas=(0.8, 0.99), fused=use_fused)
        opt_d = torch.optim.AdamW(disc.parameters(), args.lr, betas=(0.8, 0.99), fused=use_fused)
    except (RuntimeError, TypeError):
        opt_g = torch.optim.AdamW(generator_groups(gen, args), args.lr, betas=(0.8, 0.99))
        opt_d = torch.optim.AdamW(disc.parameters(), args.lr, betas=(0.8, 0.99))
    step = 0
    saved_ema = None
    if args.resume and last.exists():
        ck = torch.load(last, map_location=dev)
        gen.load_state_dict(ck["generator"]), disc.load_state_dict(ck["discriminator"])
        opt_g.load_state_dict(ck["opt_g"]), opt_d.load_state_dict(ck["opt_d"])
        step, saved_ema = ck["step"], ck.get("ema")
        print(f"resumed at step {step}", flush=True)
    elif args.init:
        ck = torch.load(args.init, map_location=dev)
        arch_changed = vocoder_arch_changed(ck.get("cfg", {}), cfg)
        own = gen.state_dict()  # excitation convs may have gained input channels: new ones start at zero
        loaded_g = 0
        old_cfg = ck.get("cfg", {})
        old_breath = (tuple(old_cfg.get("breath_edges") or Source.EDGES)) if old_cfg.get("aper") else None
        new_breath = gen.source.breath_edges if gen.source.aper else None
        rebreath = old_breath is not None and new_breath is not None and old_breath != new_breath
        if rebreath:
            print(f"breath bands {old_breath} -> {new_breath}: carrying the excitation weights over", flush=True)
        for a, b in ck["generator"].items():
            a = own_key(a, own)
            if a not in own:
                continue
            if arch_changed and a.startswith(("ups.", "src.", "res.", "post.", "pre_acts.", "post_act.")):
                continue
            if rebreath and a.startswith("src.") and own[a].dim() == 3:
                own[a].copy_(breath_inputs(b, own[a].shape, gen.source.n_in - 2 * gen.source.aper, old_breath, new_breath))
                loaded_g += 1
                continue
            if rebreath and a == "source.depth":
                own[a].zero_()
                old_pairs = list(zip(old_breath[:-1], old_breath[1:]))
                for j, pair in enumerate(zip(new_breath[:-1], new_breath[1:])):
                    if pair in old_pairs:
                        own[a][j] = b[old_pairs.index(pair)]
                loaded_g += 1
                continue
            if own[a].shape != b.shape:  # new inputs (speakers, future taps) start at zero; changed upsamplers/src keep fresh init
                grew_inputs = a.startswith("src.") and own[a].dim() == 3 and own[a].shape[0::2] == b.shape[0::2] and own[a].shape[1] > b.shape[1]
                if a.startswith(("ups.", "src.")) and not grew_inputs:  # (new breath channels go after the old inputs)
                    continue
                own[a].zero_()
                part = tuple(slice(0, min(m, n)) for m, n in zip(own[a].shape, b.shape))  # the base may also have more (speakers)
                own[a][part] = b[part]
                loaded_g += 1
            else:
                own[a].copy_(b)
                loaded_g += 1
        gen.load_state_dict(own)
        print(f"generator: {loaded_g} of {len(own)} tensors loaded (vocoder_reset={arch_changed})", flush=True)
        if not arch_changed:
            own = disc.state_dict()  # keep the discriminators whose shape is unchanged
            keep = {a: b for a, b in ck["discriminator"].items() if a in own and own[a].shape == b.shape}
            disc.load_state_dict(keep, strict=False)
            print(f"discriminator: {len(keep)} of {len(own)} tensors loaded", flush=True)
        else:
            print("discriminator: fresh init (matching reset vocoder stages)", flush=True)
        base_n = len(ck["speakers"])
        shared = min(base_n, len(spk))
        assert ck["speakers"][:shared] == list(spk)[:shared], "speaker table differs from the base run"
        if base_n > len(spk):  # trailing speakers of the base that this run does not have are left out
            print(f"dropped {base_n - len(spk)} speaker(s) of the base: {ck['speakers'][len(spk):]}", flush=True)
        if base_n < len(spk):  # new voices start from the average of the voices the base knows
            w = gen.speaker.weight.data
            w[base_n:] = w[:base_n].mean(0, keepdim=True)
            print(f"added {len(spk) - base_n} new voice(s): {list(spk)[base_n:]}", flush=True)
        print(f"initialised from {args.init} (step {ck['step']})", flush=True)
    # The average of the generator's weights: the state_dict's tensors share the parameters' storage, so
    # `live` follows every optimiser step. last.pt keeps the raw weights (to resume or fine-tune from) and
    # the average under "ema"; the decoder files hold the average.
    ema = live = None
    if args.ema:
        own = gen.state_dict()
        names = [a for a, b in own.items() if b.is_floating_point()]
        live = [own[a] for a in names]
        ema = {a: (saved_ema or {}).get(a, own[a]).detach().clone().float() for a in names}
        if saved_ema is None and step:
            print("the checkpoint has no weight average: it starts from the current weights", flush=True)
    decay = lambda s: 0.999996**s * min(1.0, (s + 1) / max(args.lr_warmup, 1))  # noqa: E731  (halves every ~170k steps)
    if args.lr_end is not None:
        slow = decay
        decay = lambda s: slow(s) * (1.0 - (1.0 - args.lr_end) * min(s / max(args.steps, 1), 1.0))  # noqa: E731
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, decay, last_epoch=-1)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, decay, last_epoch=-1)
    for _ in range(step):
        sch_g.step(), sch_d.step()

    anchor_params: list[torch.nn.Parameter] = []
    anchor_refs: list[torch.Tensor] = []
    anchor_numel = 0
    if args.base_reg > 0 and args.init:
        ref_gen = torch.load(args.init, map_location=dev)["generator"]
        for pname, param in gen.named_parameters():
            if pname.startswith(("speaker.", "pre_cond.", "post.")) or ".cond." in pname:
                continue
            if pname in ref_gen and ref_gen[pname].shape == param.shape:
                anchor_params.append(param)
                anchor_refs.append(ref_gen[pname].detach().to(dtype=param.dtype).clone())
                anchor_numel += param.numel()
        del ref_gen
        if anchor_numel:
            print(f"L2-SP base anchor active on {len(anchor_params)} shared tensors ({anchor_numel / 1e6:.1f}M params, weight={args.base_reg})", flush=True)

    silence_share = (0.06 if args.expressive else 0.0) if args.silence_share < 0 else args.silence_share
    loader_gen = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    loader = torch.utils.data.DataLoader(
        Crops(spk, args.seconds, args.steps * args.batch, args.only, silence_share=silence_share,
              prefer_share=args.prefer_share), batch_size=args.batch,
        num_workers=args.workers, drop_last=True, persistent_workers=True,
        worker_init_fn=_seeded_worker if args.seed is not None else _quiet_worker, generator=loader_gen,
    )
    # Reconstruct frames that end before the encoder's zero-padded lookahead region.
    t_total = int(args.seconds * 100)
    step_frames = 1 if content_hz == 100 else 2
    hi = t_total - step_frames * (k + 2)
    lo = hi - args.segment
    cmel = CausalMel().to(dev)
    spec_loss = SpecLoss(f_max=f_max).to(dev)
    energy_loss = EnergyLoss(f_max=f_max).to(dev)
    tilt_loss = TiltLoss().to(dev)
    bank = None
    if args.index_bank:
        bank_cache = (
            out / f"bank_{args.index_bank}.pt"
            if args.only
            else Path("runs/cache") / f"bank_{Path(args.encoder).parent.name}_{args.index_bank}.pt"
        )
        bank = build_bank(spk, enc, args.index_bank, dev, bank_cache, only=args.only)
        print(f"bank {tuple(bank.shape)}", flush=True)
    log, shown = {}, ""

    # bfloat16 only where the GPU does it natively (NVIDIA RTX 30 series and newer, recent AMD); elsewhere it
    # would be emulated, slower than full precision.
    use_bf16 = False
    if args.bf16 and "cuda" in str(dev):
        with torch.cuda.device(dev):
            use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        print("training in bfloat16" if use_bf16 else "this GPU has no native bfloat16: training in full precision", flush=True)

    def amp():
        """bfloat16 for the networks when --bf16; the spectrogram front ends switch it off for themselves."""
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)

    # --xspk compares each converted crop with the same crop rebuilt as its own speaker by the model as it started
    # (frozen: a live teacher could meet the loss by flattening both)
    teacher = None
    if args.xspk:
        import copy

        teacher = copy.deepcopy(gen).eval().requires_grad_(False)
    prog = Progress(args.steps, step)
    first_step = step  # --h-smooth ramps in from here
    stop = {"now": False}  # set by Ctrl-C or a terminate signal: save a checkpoint, then leave

    def _stop(*_):
        stop["now"] = True

    signal.signal(signal.SIGINT, _stop), signal.signal(signal.SIGTERM, _stop)
    if stop_before_training(stop_file):
        return
    starting_step = step
    for wav, s in loader:
        if step >= args.steps:
            break
        if step == starting_step and stop_before_training(stop_file):
            return
        wav, s = wav.to(dev, non_blocking=True), s.to(dev)
        src = wav
        if args.noise_aug:  # what the microphone hears (src) differs from what should come out (wav)
            src, wav = add_noise(wav, args.noise_aug)
        elif silence_share > 0:
            src = add_silent_transients(src, wav)
        if args.colour_aug:
            src = colour(src, args.colour_aug)
        if args.breath_aug:  # breathier or cleaner voicing in, the voice's own breathiness out (loudness as it was)
            _, f0, voicing, loud = extract_all(None, rmvpe, src, content=False)
            src = breathiness(src, f0[:, : src.shape[1] // FRAME], args.breath_aug)
            content = extract_all(enc, None, src, pitch=False)[0]
        else:
            content, f0, voicing, loud = extract_all(enc, rmvpe, src)
        if args.ps_loudness:  # what conversion feeds the decoder (pitch_sync_loudness), not a plain 10 ms RMS
            loud = pitch_sync_loudness(src, f0)[:, : loud.shape[1]]
        warp_k = None
        if args.perturb and random.random() < args.perturb:
            warp_k = random.choice(WARP_STEPS)
            content = warped_content(enc, src, content.shape[1], k=warp_k)
        elif bank is not None:
            content = looked_up(content, bank, s)
        tn = training_tone(wav, args.tone, warp_k=warp_k) if args.tone else None
        env = training_env(src, f0, loud, warp_k, args.rel_env) if args.rel_env is not None else None
        v_in = voicing if args.expressive else None
        f0_raw = f0  # breath, loudness, tone and envelope are measured on the input's own pitch, as conversion does
        if args.smooth_f0:  # the pitch the decoder gets is smoothed as the runtime smooths it (stream.smooth_f0)
            f0 = smooth_f0_batch(f0)
        with amp():
            h, g = gen.features(content, f0, loud, s, cmel(wav) if args.mel_cond else None, tn, voicing=v_in, env=env)
        th = h.shape[-1]
        # measured on what the microphone hears, as a stream can (each frame from the audio up to its end)
        breath = aperiodicity(src, f0_raw, causal=gen.causal_aper, edges=gen.source.breath_edges)[:, :th] if gen.source.aper else None
        exc = gen.source(f0[:, :th], voicing=None if v_in is None else v_in[:, :th], ap=breath)
        # The spectrogram vocoder gets the audio before the crop (frame lo's window covers it) and one frame
        # after it (the crop's last hop needs frame hi), so the crop's edges come out as a stream makes them.
        sl = 1 if gen.spec is not None else 0
        assert lo >= sl and hi + sl <= th, "the crop needs a frame of room on each side"
        reg = (gen.register_vec(f0[:, lo : hi + sl], None if v_in is None else v_in[:, lo : hi + sl])
               if gen.reg_cond is not None else None)

        def synth(e):
            y = gen.generate(h[..., lo : hi + sl], g, e[..., (lo - sl) * FRAME : (hi + sl) * FRAME], reg=reg, hist=bool(sl))
            return y[..., : (hi - lo) * FRAME]

        with amp():
            fake = synth(exc).float()
        real = wav[:, None, lo * FRAME : hi * FRAME]
        if gen.spec is not None and gen.spec.sr < 48000:  # the same band as the output, for the discriminators too
            real = gen.spec.up(gen.spec.down(real))[..., : real.shape[-1]]

        # Real and generated audio in one pass: the discriminators treat every example on its own, so
        # this is the same as two passes, with half the kernel launches.
        with amp():
            loss_d = d_loss(*split_outputs(disc(torch.cat([real, fake.detach()])), real.shape[0]))
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        if step < args.d_warmup:
            step += 1
            sch_g.step(), sch_d.step()
            prog.update(step, f"warmup d {loss_d.item():.3f}")
            continue
        loss_mel = mel_loss(fake, real)
        with torch.no_grad(), amp():
            real_out = disc(real)
        # The generator's loss reaches it through the discriminators, but their own weight gradients
        # from it were only thrown away (cleared before their next step): skip computing them.
        disc.requires_grad_(False)
        with amp():
            adv, fm = g_loss(real_out, disc(fake))
        loss_g = adv + 2.0 * fm + 45.0 * loss_mel
        if args.stft_loss:
            loss_stft = spec_loss(fake, real)
            loss_g = loss_g + args.stft_loss * loss_stft
            log["stft"] = log.get("stft", 0.0) + loss_stft.item() / 100
        if args.decorr:
            # The same frames again with fresh noise in the excitation. Real breath noise is different every
            # time; without this the decoder computes one fixed noise-like pattern from the features and
            # ignores the noise it is given. Penalise the per-frame correlation of the two outputs where unvoiced
            # (or half-voiced in laughs/sighs), but never on silent target frames where the output should be 0.
            exc2 = gen.source(f0[:, :th], voicing=None if v_in is None else v_in[:, :th], ap=breath)
            with amp():
                again = synth(exc2).float()
            a, b = (y[:, 0].unflatten(1, (-1, FRAME)) for y in (fake, again))
            a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
            corr = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-5)
            audible = (real[:, 0].unflatten(1, (-1, FRAME)).pow(2).mean(-1).sqrt() > 3e-4).float()
            quiet = ((1.0 - v_in[:, lo:hi]).pow(2) if v_in is not None else (f0[:, lo:hi] == 0).float()) * audible
            loss_dc = (corr.pow(2) * quiet).sum() / quiet.sum().clamp_min(1.0)
            if breath is not None or args.vowel_breath:
                # Vowels too: per band from --breath-from up, the output may be no more regular than the
                # target is there. With (1 - voicing)^2 above, vowels are never asked for fresh noise, and
                # the spectral losses reward a fixed, clean answer (a buzzy, robotic voice).
                edges = breath_edges(args.breath_from)
                ap_t = aperiodicity(wav, f0, edges=edges)[:, lo:hi]  # the target's own, per band
                vowel = (v_in[:, lo:hi] if v_in is not None else (f0[:, lo:hi] > 0).float()) * audible
                if args.breath_flat > 0:
                    vowel = vowel * flat_pitch(f0[:, lo:hi], args.breath_flat)
                loss_vb = breath_penalty(fake[:, 0], again[:, 0], ap_t, vowel, edges)
                loss_dc = loss_dc + loss_vb
                log["vbreath"] = log.get("vbreath", 0.0) + loss_vb.item() / 100
                if args.breath_cap:
                    loss_bc = breath_cap(fake[:, 0], again[:, 0], real[:, 0], f0[:, lo:hi], vowel, edges)
                    loss_g = loss_g + args.breath_cap * loss_bc
                    log["bcap"] = log.get("bcap", 0.0) + loss_bc.item() / 100
            loss_g = loss_g + args.decorr * loss_dc
            log["decorr"] = log.get("decorr", 0.0) + loss_dc.item() / 100
        if silence_share > 0:
            real_f = real[:, 0].unflatten(1, (-1, FRAME))
            silent_mask = (real_f.pow(2).mean(-1).sqrt() < 1e-4).float()
            if silent_mask.any():
                fake_f = fake[:, 0].unflatten(1, (-1, FRAME))
                loss_sil = (fake_f.abs().mean(-1) * silent_mask).sum() / silent_mask.sum().clamp_min(1.0)
                loss_g = loss_g + 40.0 * loss_sil
                log["sil"] = log.get("sil", 0.0) + loss_sil.item() / 100
        if args.energy_loss:
            loss_en = energy_loss(fake, real)
            loss_g = loss_g + args.energy_loss * loss_en
            log["energy"] = log.get("energy", 0.0) + loss_en.item() / 100
        if args.h_smooth:
            loss_hs = h_smooth_penalty(h[..., lo:hi], f0[:, lo:hi], loud[:, lo:hi])  # only what's synthesised
            loss_g = loss_g + args.h_smooth * min(1.0, (step - first_step + 1) / 500) * loss_hs
            log["hsmooth"] = log.get("hsmooth", 0.0) + loss_hs.item() / 100
        if args.tilt_loss:
            audible_t = (real[:, 0].unflatten(1, (-1, FRAME)).pow(2).mean(-1).sqrt() > 3e-4).float()
            vw = (v_in[:, lo:hi] if v_in is not None else (f0[:, lo:hi] > 0).float()) * audible_t
            loss_tl = tilt_loss(fake, real, f0[:, lo:hi], vw)
            loss_g = loss_g + args.tilt_loss * loss_tl
            log["tilt"] = log.get("tilt", 0.0) + loss_tl.item() / 100
        if args.xspk and env is not None and warp_k is None:  # warped crops: the content isn't the clean voice's
            loss_x, adv_x, creak = cross_speaker_loss(gen, teacher, disc, args, amp, content, f0, loud, s, tn, v_in, env,
                                                      breath, wav, lo, hi, sl)
            if loss_x is not None:
                loss_g = loss_g + args.xspk * loss_x + args.xspk_adv * adv_x
                log["xspk"] = log.get("xspk", 0.0) + loss_x.item() / 100
                log["creak"] = log.get("creak", 0.0) + creak / 100  # share of the compared frames that are creak
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        if anchor_params:
            with torch.no_grad():
                diffs = torch._foreach_sub(anchor_params, anchor_refs)
                grads = []
                for p in anchor_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads.append(p.grad)
                torch._foreach_add_(grads, diffs, alpha=2.0 * args.base_reg / anchor_numel)
                loss_reg = torch.stack(torch._foreach_norm(diffs)).pow(2).sum() / anchor_numel
                log["reg"] = log.get("reg", 0.0) + loss_reg.item() / 100
        disc.requires_grad_(True)
        opt_g.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.values()), live, 1.0 - min(args.ema, (1 + step) / (10 + step)))
        sch_g.step(), sch_d.step()
        step += 1

        for key, v in (("mel", loss_mel), ("d", loss_d), ("adv", adv), ("fm", fm)):
            log[key] = log.get(key, 0.0) + v.item() / 100
        if step % 100 == 0:
            shown, log = " ".join(f"{a} {b:.3f}" for a, b in log.items()), {}
        prog.update(step, shown)
        if stop_file.is_file():
            stop["now"] = True
        if step % args.save_every == 0 or step == args.steps or stop["now"]:
            prog.pause()
            ck = {
                "generator": gen.state_dict(), "discriminator": disc.state_dict(),
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(), "step": step,
                "cfg": cfg, "speakers": list(spk), "encoder": args.encoder,  # a hint only: causalvc.voice.encoder_path falls back to the shared encoder
            }
            if ema is not None:
                ck["ema"] = ema
            last_partial = last.with_suffix(".pt.part")
            torch.save(ck, last_partial)
            last_partial.replace(last)
            slim = {a: b for a, b in ck.items() if a not in ("discriminator", "opt_g", "opt_d", "ema")}
            if ema is not None:
                slim["generator"] = {**ck["generator"], **ema}
            torch.save(slim, out / "decoder.pt")
            if args.voice:  # every checkpoint of a voice is kept, so different amounts of training can be compared
                torch.save(slim, out / f"decoder-{step}s.pt")
                if on_save:
                    on_save(step, out / f"decoder-{step}s.pt")
            elif step % (4 * args.save_every) == 0:
                torch.save(slim, out / f"decoder_{step // 1000}k.pt")
            gen.eval()
            if not args.mel_cond and sample_pairs and not stop["now"]:
                write_samples(out / "decoder.pt", out / "samples" / f"step_{step // 1000:04d}k", sample_pairs, dev)
            gen.train()
            prog.resume()
            prog.note(f"saved {out / 'decoder.pt'} at step {step}")
            if stop["now"]:
                stop_file.unlink(missing_ok=True)
                prog.note(f"stopped at step {step} of {args.steps}; run the same command again to resume")
                break


if __name__ == "__main__":
    main()
