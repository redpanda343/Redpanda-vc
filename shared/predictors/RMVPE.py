import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from librosa.filters import mel
from typing import List

from shared.tpu import autocast_context, is_tpu_device, require_tpu

N_MELS = 128
N_CLASS = 360


class ConvBlockRes(nn.Module):
    """
    A convolutional block with residual connection.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        momentum (float): Momentum for batch normalization.
    """

    def __init__(self, in_channels, out_channels, momentum=0.01):
        super(ConvBlockRes, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1),
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))
            self.is_shortcut = True
        else:
            self.is_shortcut = False

    def forward(self, x, mask=None):
        if mask is None:
            if self.is_shortcut:
                return self.conv(x) + self.shortcut(x)
            return self.conv(x) + x
        x = x * mask
        h = self.conv[0](x)
        h = self.conv[1](h)
        h = self.conv[2](h)
        h = h * mask
        h = self.conv[3](h)
        h = self.conv[4](h)
        h = self.conv[5](h)
        out = h + (self.shortcut(x) if self.is_shortcut else x)
        return out * mask


class ResEncoderBlock(nn.Module):
    """
    A residual encoder block.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (tuple): Size of the average pooling kernel.
        n_blocks (int): Number of convolutional blocks in the block.
        momentum (float): Momentum for batch normalization.
    """

    def __init__(
        self, in_channels, out_channels, kernel_size, n_blocks=1, momentum=0.01
    ):
        super(ResEncoderBlock, self).__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList()
        self.conv.append(ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if self.kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x, mask=None):
        for i in range(self.n_blocks):
            x = self.conv[i](x, mask=mask)
        if self.kernel_size is not None:
            return x, self.pool(x)
        else:
            return x


class Encoder(nn.Module):
    """
    The encoder part of the DeepUnet.

    Args:
        in_channels (int): Number of input channels.
        in_size (int): Size of the input tensor.
        n_encoders (int): Number of encoder blocks.
        kernel_size (tuple): Size of the average pooling kernel.
        n_blocks (int): Number of convolutional blocks in each encoder block.
        out_channels (int): Number of output channels for the first encoder block.
        momentum (float): Momentum for batch normalization.
    """

    def __init__(
        self,
        in_channels,
        in_size,
        n_encoders,
        kernel_size,
        n_blocks,
        out_channels=16,
        momentum=0.01,
    ):
        super(Encoder, self).__init__()
        self.n_encoders = n_encoders
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels = []
        for i in range(self.n_encoders):
            self.layers.append(
                ResEncoderBlock(
                    in_channels, out_channels, kernel_size, n_blocks, momentum=momentum
                )
            )
            self.latent_channels.append([out_channels, in_size])
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor, mask=None):
        concat_tensors: List[torch.Tensor] = []
        masks = []
        x = self.bn(x)
        if mask is not None:
            x = x * mask
        for i in range(self.n_encoders):
            masks.append(mask)
            t, x = self.layers[i](x, mask=mask)
            concat_tensors.append(t)
            if mask is not None:
                mask = F.avg_pool2d(mask, kernel_size=(2, 1))
        return x, concat_tensors, mask, masks


class Intermediate(nn.Module):
    """
    The intermediate layer of the DeepUnet.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        n_inters (int): Number of convolutional blocks in the intermediate layer.
        n_blocks (int): Number of convolutional blocks in each intermediate block.
        momentum (float): Momentum for batch normalization.
    """

    def __init__(self, in_channels, out_channels, n_inters, n_blocks, momentum=0.01):
        super(Intermediate, self).__init__()
        self.n_inters = n_inters
        self.layers = nn.ModuleList()
        self.layers.append(
            ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum)
        )
        for _ in range(self.n_inters - 1):
            self.layers.append(
                ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum)
            )

    def forward(self, x, mask=None):
        for i in range(self.n_inters):
            x = self.layers[i](x, mask=mask)
        return x


class ResDecoderBlock(nn.Module):
    """
    A residual decoder block.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        stride (tuple): Stride for transposed convolution.
        n_blocks (int): Number of convolutional blocks in the block.
        momentum (float): Momentum for batch normalization.
    """

    def __init__(self, in_channels, out_channels, stride, n_blocks=1, momentum=0.01):
        super(ResDecoderBlock, self).__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.n_blocks = n_blocks
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x, concat_tensor, mask=None):
        x = self.conv1(x)
        if mask is not None:
            x = x * mask
        x = torch.cat((x, concat_tensor), dim=1)
        for i in range(self.n_blocks):
            x = self.conv2[i](x, mask=mask)
        return x


class Decoder(nn.Module):
    """
    The decoder part of the DeepUnet.

    Args:
        in_channels (int): Number of input channels.
        n_decoders (int): Number of decoder blocks.
        stride (tuple): Stride for transposed convolution.
        n_blocks (int): Number of convolutional blocks in each decoder block.
        momentum (float): Momentum for batch normalization.
    """

    def __init__(self, in_channels, n_decoders, stride, n_blocks, momentum=0.01):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList()
        self.n_decoders = n_decoders
        for _ in range(self.n_decoders):
            out_channels = in_channels // 2
            self.layers.append(
                ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum)
            )
            in_channels = out_channels

    def forward(self, x, concat_tensors, masks=None):
        for i in range(self.n_decoders):
            m = masks[-1 - i] if masks is not None else None
            x = self.layers[i](x, concat_tensors[-1 - i], mask=m)
        return x


class DeepUnet(nn.Module):
    """
    The DeepUnet architecture.

    Args:
        kernel_size (tuple): Size of the average pooling kernel.
        n_blocks (int): Number of convolutional blocks in each encoder/decoder block.
        en_de_layers (int): Number of encoder/decoder layers.
        inter_layers (int): Number of convolutional blocks in the intermediate layer.
        in_channels (int): Number of input channels.
        en_out_channels (int): Number of output channels for the first encoder block.
    """

    def __init__(
        self,
        kernel_size,
        n_blocks,
        en_de_layers=5,
        inter_layers=4,
        in_channels=1,
        en_out_channels=16,
    ):
        super(DeepUnet, self).__init__()
        self.encoder = Encoder(
            in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels
        )
        self.intermediate = Intermediate(
            self.encoder.out_channel // 2,
            self.encoder.out_channel,
            inter_layers,
            n_blocks,
        )
        self.decoder = Decoder(
            self.encoder.out_channel, en_de_layers, kernel_size, n_blocks
        )

    def forward(self, x, mask=None):
        x, concat_tensors, mask_low, masks = self.encoder(x, mask=mask)
        x = self.intermediate(x, mask=mask_low)
        x = self.decoder(x, concat_tensors, masks=masks)
        return x


class E2E(nn.Module):
    """
    The end-to-end model.

    Args:
        n_blocks (int): Number of convolutional blocks in each encoder/decoder block.
        n_gru (int): Number of GRU layers.
        kernel_size (tuple): Size of the average pooling kernel.
        en_de_layers (int): Number of encoder/decoder layers.
        inter_layers (int): Number of convolutional blocks in the intermediate layer.
        in_channels (int): Number of input channels.
        en_out_channels (int): Number of output channels for the first encoder block.
    """

    def __init__(
        self,
        n_blocks,
        n_gru,
        kernel_size,
        en_de_layers=5,
        inter_layers=4,
        in_channels=1,
        en_out_channels=16,
    ):
        super(E2E, self).__init__()
        self.unet = DeepUnet(
            kernel_size,
            n_blocks,
            en_de_layers,
            inter_layers,
            in_channels,
            en_out_channels,
        )
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        if n_gru:
            self.fc = nn.Sequential(
                BiGRU(3 * 128, 256, n_gru),
                nn.Linear(512, N_CLASS),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3 * N_MELS, N_CLASS), nn.Dropout(0.25), nn.Sigmoid()
            )

    def forward(self, mel):
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        x = self.fc(x)
        return x


class MelSpectrogram(torch.nn.Module):
    """
    Extracts Mel-spectrogram features from audio.

    Args:
        n_mel_channels (int): Number of Mel-frequency bands.
        sample_rate (int): Sampling rate of the audio.
        win_length (int): Length of the window function in samples.
        hop_length (int): Hop size between frames in samples.
        n_fft (int, optional): Length of the FFT window. Defaults to None, which uses win_length.
        mel_fmin (int, optional): Minimum frequency for the Mel filter bank. Defaults to 0.
        mel_fmax (int, optional): Maximum frequency for the Mel filter bank. Defaults to None.
        clamp (float, optional): Minimum value for clamping the Mel-spectrogram. Defaults to 1e-5.
    """

    def __init__(
        self,
        n_mel_channels,
        sample_rate,
        win_length,
        hop_length,
        n_fft=None,
        mel_fmin=0,
        mel_fmax=None,
        clamp=1e-5,
    ):
        super().__init__()
        n_fft = win_length if n_fft is None else n_fft
        self.hann_window = {}
        mel_basis = mel(
            sr=sample_rate,
            n_fft=n_fft,
            n_mels=n_mel_channels,
            fmin=mel_fmin,
            fmax=mel_fmax,
            htk=True,
        )
        mel_basis = torch.from_numpy(mel_basis).float()
        self.register_buffer("mel_basis", mel_basis)
        self.n_fft = win_length if n_fft is None else n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sample_rate = sample_rate
        self.n_mel_channels = n_mel_channels
        self.clamp = clamp

    def forward(self, audio, keyshift=0, speed=1, center=True):
        with autocast_context(audio.device.type, enabled=False):
            audio = audio.float()
            factor = 2 ** (keyshift / 12)
            n_fft_new = int(np.round(self.n_fft * factor))
            win_length_new = int(np.round(self.win_length * factor))
            hop_length_new = int(np.round(self.hop_length * speed))
            keyshift_key = str(keyshift) + "_" + str(audio.device)
            if keyshift_key not in self.hann_window:
                self.hann_window[keyshift_key] = torch.hann_window(win_length_new).to(
                    audio.device
                )
            fft = torch.stft(
                audio,
                n_fft=n_fft_new,
                hop_length=hop_length_new,
                win_length=win_length_new,
                window=self.hann_window[keyshift_key],
                center=center,
                return_complex=True,
            )

            magnitude = torch.sqrt(fft.real.pow(2) + fft.imag.pow(2))
            if keyshift != 0:
                size = self.n_fft // 2 + 1
                resize = magnitude.size(1)
                if resize < size:
                    magnitude = F.pad(magnitude, (0, 0, 0, size - resize))
                magnitude = magnitude[:, :size, :] * self.win_length / win_length_new
            mel_output = torch.matmul(self.mel_basis.float(), magnitude)
            log_mel_spec = torch.log(torch.clamp(mel_output, min=self.clamp))
            return log_mel_spec


class RMVPE0Predictor:
    """
    A predictor for fundamental frequency (F0) based on the RMVPE0 model.

    Args:
        model_path (str): Path to the RMVPE0 model file.
        device (str, optional): Device to use for computation. Defaults to None, which uses CUDA if available.
    """

    def __init__(self, model_path, device=None):
        self.resample_kernel = {}
        self.device = device
        self.is_tpu = is_tpu_device(device)
        if self.is_tpu:
            require_tpu()
        model = E2E(4, 1, (2, 2))
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt)
        model.eval()
        self.model = model.float()
        mel_device = "cpu" if self.is_tpu else device
        self.mel_extractor = MelSpectrogram(
            N_MELS, 16000, 1024, 160, None, 30, 8000
        ).float().to(mel_device)
        if self.is_tpu:
            # Keep STFT/mel and BiGRU head on CPU; run the 2D DeepUnet + CNN on TPU.
            self.model.unet = self.model.unet.to(device)
            self.model.cnn = self.model.cnn.to(device)
            self.model.fc = self.model.fc.to("cpu")
        else:
            self.model = self.model.to(device)
        cents_mapping = 20 * np.arange(N_CLASS) + 1997.3794084376191
        self.cents_mapping = np.pad(cents_mapping, (4, 4))
        decode_device = "cpu" if self.is_tpu else device
        self._decode_offsets = torch.arange(-4, 5, device=decode_device, dtype=torch.long)

    def mel2hidden(self, mel, chunk_size=32000, network=None):
        """
        Converts Mel-spectrogram features to hidden representation.

        Args:
            mel (torch.Tensor): Mel-spectrogram features.
        """
        dev_type = (
            torch.device(self.device).type
            if self.device is not None
            else mel.device.type
        )
        with torch.no_grad(), autocast_context(dev_type, enabled=False):
            mel = mel.to(dtype=next(self.model.unet.parameters()).dtype)
            n_frames = mel.shape[-1]
            pad_len = 32 * ((n_frames - 1) // 32 + 1) - n_frames
            if pad_len > 0:
                pad_mode = "reflect" if pad_len < n_frames else "replicate"
                mel = F.pad(mel, (0, pad_len), mode=pad_mode)

            output_chunks = []
            pad_frames = mel.shape[-1]
            for start in range(0, pad_frames, chunk_size):
                end = min(start + chunk_size, pad_frames)
                mel_chunk = mel[..., start:end]
                assert (
                    mel_chunk.shape[-1] % 32 == 0
                ), "chunk_size must be divisible by 32"
                if self.is_tpu and network is None:
                    c_frames = mel_chunk.shape[-1]
                    bucket_frames = max(512, ((c_frames + 511) // 512) * 512)
                    if bucket_frames > c_frames:
                        mel_chunk = F.pad(mel_chunk, (0, bucket_frames - c_frames))
                    mask = torch.zeros(
                        (mel_chunk.shape[0], 1, bucket_frames, 1), dtype=torch.float32
                    )
                    mask[:, :, :c_frames, :] = 1.0
                    mel_tpu = mel_chunk.to(self.device).transpose(-1, -2).unsqueeze(1)
                    mask_tpu = mask.to(self.device)
                    x = self.model.cnn(self.model.unet(mel_tpu, mask=mask_tpu)) * mask_tpu
                    x = x.transpose(1, 2).flatten(-2)
                    x_cpu = x.float().cpu()[:, :c_frames, :]
                    with autocast_context("cpu", enabled=False):
                        out_chunk = self.model.fc(x_cpu)
                else:
                    if self.device is not None and mel_chunk.device != torch.device(self.device):
                        mel_chunk = mel_chunk.to(self.device)
                    out_chunk = (self.model if network is None else network)(mel_chunk)
                output_chunks.append(out_chunk)

            hidden = torch.cat(output_chunks, dim=1)
        return hidden[:, :n_frames]

    def decode(self, hidden, thred=0.03, center=None):
        """
        Decodes hidden representation to F0.

        Args:
            hidden (np.ndarray): Hidden representation.
            thred (float, optional): Threshold for salience. Defaults to 0.03.
        """
        cents_pred = self.to_local_average_cents(hidden, thred=thred, center=center)
        f0 = 10 * (2 ** (cents_pred / 1200))
        f0[f0 == 10] = 0
        return f0

    def infer_from_audio(self, audio, thred=0.03, decoder=None, network=None, mel_network=None):
        """
        Infers F0 from audio.

        Args:
            audio (np.ndarray): Audio signal.
            thred (float, optional): Threshold for salience. Defaults to 0.03.
        """
        mel_device = "cpu" if self.is_tpu and mel_network is None else self.device
        audio = torch.as_tensor(audio, device=mel_device, dtype=torch.float32).unsqueeze(0)
        mel_dev_type = torch.device(mel_device).type if mel_device is not None else "cpu"
        with autocast_context(mel_dev_type, enabled=False):
            mel = (self.mel_extractor if mel_network is None else mel_network)(audio)
        hidden = self.mel2hidden(mel, network=network)
        hidden = hidden.squeeze(0).float().cpu().numpy()
        center = decoder(hidden, thred) if decoder is not None else None
        f0 = self.decode(hidden, thred=thred, center=center)
        return f0

    def _decode_hidden_batch(self, hidden, lengths, thred=0.03):
        """
        GPU-assisted local-average-cents decode matching `decode()` in float64,
        copying only the 9-bin window around each frame's argmax to CPU instead
        of all 360 salience bins.
        """
        hidden_f32 = hidden.float()
        center = hidden_f32.argmax(dim=-1)
        maxx = hidden_f32.max(dim=-1).values
        salience_padded = F.pad(hidden_f32, (4, 4))
        offsets = self._decode_offsets
        if offsets.device != hidden_f32.device:
            offsets = offsets.to(hidden_f32.device)
            self._decode_offsets = offsets
        idx = (center + 4).unsqueeze(-1) + offsets
        local_salience = salience_padded.gather(-1, idx)

        idx_np = idx.cpu().numpy()
        local_np = local_salience.cpu().numpy()
        maxx_np = maxx.cpu().numpy()

        results = []
        for b, n_frames in enumerate(lengths):
            b_idx = idx_np[b, :n_frames]
            b_local = local_np[b, :n_frames]
            b_max = maxx_np[b, :n_frames]
            product_sum = np.sum(b_local * self.cents_mapping[b_idx], axis=1)
            weight_sum = np.sum(b_local, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                cents_pred = product_sum / weight_sum
            cents_pred[b_max <= thred] = 0
            f0 = 10 * (2 ** (cents_pred / 1200))
            f0[f0 == 10] = 0
            results.append(f0)
        return results

    def _finish_pitch_batch(self, x_fc, chunk, clip_chunks):
        """Run the CPU pitch head for disjoint (clip, part) pairs."""
        with torch.no_grad(), autocast_context(x_fc.device.type, enabled=False):
            # The reverse GRU must stop at each clip's own 32-frame
            # boundary. Never feed it bucket padding or dummy rows.
            groups = {}
            for row, (_, _, length, _) in enumerate(chunk):
                groups.setdefault(length, []).append(row)
            for length, rows in groups.items():
                if len(rows) == len(chunk):
                    inputs = x_fc[:len(chunk), :length, :]
                else:
                    inputs = x_fc[rows, :length, :]
                outputs = self.model.fc(inputs.contiguous())
                for result_row, row in enumerate(rows):
                    orig_idx, chunk_idx, _, _ = chunk[row]
                    clip_chunks[orig_idx][chunk_idx] = outputs[result_row : result_row + 1]

    def infer_from_audio_batch_tpu(
        self, audios, thred=0.03, batch_size=8, bucket_step=512, chunk_size=32000,
        *, head_pool=None, compact=False,
    ):
        """
        Fixed-shape batched FP32 pitch extraction for TPU with exact 32-frame
        boundary masking through DeepUnet + CNN on TPU and BiGRU head on CPU.
        Matches `infer_from_audio` / `mel2hidden`, including `chunk_size` splitting.
        """
        if not audios:
            return []
        assert chunk_size % 32 == 0, "chunk_size must be divisible by 32"
        batch_size = max(1, int(batch_size))
        unet_device = next(self.model.unet.parameters()).device
        fc_device = next(self.model.fc.parameters()).device
        mel_device = self.mel_extractor.mel_basis.device
        results = [None] * len(audios)
        clip_n_frames = [0] * len(audios)
        clip_chunks = [None] * len(audios)

        buckets = {}
        with torch.no_grad(), autocast_context(mel_device.type, enabled=False):
            for orig_idx, audio in enumerate(audios):
                audio_t = torch.as_tensor(
                    audio, device=mel_device, dtype=torch.float32
                ).unsqueeze(0)
                mel = self.mel_extractor(audio_t).float()
                n_frames = mel.shape[-1]
                pad_len = 32 * ((n_frames - 1) // 32 + 1) - n_frames
                if pad_len > 0:
                    pad_mode = "reflect" if pad_len < n_frames else "replicate"
                    mel = F.pad(mel, (0, pad_len), mode=pad_mode)
                pad_frames = mel.shape[-1]
                num_chunks = (pad_frames + chunk_size - 1) // chunk_size
                clip_n_frames[orig_idx] = n_frames
                clip_chunks[orig_idx] = [None] * num_chunks
                for chunk_idx, start in enumerate(range(0, pad_frames, chunk_size)):
                    end = min(start + chunk_size, pad_frames)
                    mel_chunk = mel[..., start:end]
                    c_frames = mel_chunk.shape[-1]
                    bucket_frames = max(
                        bucket_step,
                        ((c_frames + bucket_step - 1) // bucket_step) * bucket_step,
                    )
                    buckets.setdefault(bucket_frames, []).append(
                        (orig_idx, chunk_idx, c_frames, mel_chunk)
                    )

        pending = None
        for padded_size, items in buckets.items():
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                # Do not reorder/split a mixed batch or shorten the 32-frame
                # boundary used by the GRU. Add at most one extra TPU shape.
                bucket_frames = padded_size
                if compact and padded_size == 512 and all(row[2] <= 320 for row in chunk):
                    bucket_frames = 320
                valid_count = len(chunk)
                padded_mels = []
                mask = torch.zeros(
                    (batch_size, 1, bucket_frames, 1), dtype=torch.float32
                )
                for idx in range(batch_size):
                    if idx < valid_count:
                        _, _, c_f, m = chunk[idx]
                        if bucket_frames > c_f:
                            m = F.pad(m, (0, bucket_frames - c_f))
                        padded_mels.append(m)
                        mask[idx, :, :c_f, :] = 1.0
                    else:
                        padded_mels.append(
                            torch.zeros(
                                (1, N_MELS, bucket_frames),
                                dtype=torch.float32,
                                device=mel_device,
                            )
                        )

                mel_batch = torch.cat(padded_mels, dim=0)
                with torch.no_grad(), autocast_context(
                    unet_device.type, enabled=False
                ):
                    mel_dev = mel_batch.to(unet_device).transpose(-1, -2).unsqueeze(1)
                    mask_dev = mask.to(unet_device)
                    x = self.model.cnn(self.model.unet(mel_dev, mask=mask_dev)) * mask_dev
                    x = x.transpose(1, 2).flatten(-2)
                    x_fc = x.float().to(fc_device)

                # Only the CPU result goes to the worker. Keep the TPU runtime
                # on the caller thread and bound the queue to one previous batch.
                if pending is not None:
                    pending.result()
                if head_pool is None:
                    self._finish_pitch_batch(x_fc, chunk, clip_chunks)
                else:
                    pending = head_pool.submit(self._finish_pitch_batch, x_fc, chunk, clip_chunks)

        if pending is not None:
            pending.result()

        for orig_idx in range(len(audios)):
            hidden = (
                torch.cat(clip_chunks[orig_idx], dim=1)[:, : clip_n_frames[orig_idx]]
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
            results[orig_idx] = self.decode(hidden, thred=thred)
        return results

    def infer_from_audio_batch(
        self, audios, thred=0.03, max_batch_size=32, max_batch_frames=12288
    ):
        """
        Batched FP32 pitch extraction mathematically equivalent to calling
        `infer_from_audio` on each clip independently.

        Each clip's mel-spectrogram is computed and reflect-padded to its own
        32-frame multiple, then clips sharing the exact same padded frame length
        are stacked and passed through the U-Net + BiGRU in one batch.
        """
        if not audios:
            return []
        if self.is_tpu:
            return self.infer_from_audio_batch_tpu(
                audios, thred=thred, batch_size=max_batch_size
            )
        if len(audios) == 1:
            return [self.infer_from_audio(audios[0], thred=thred)]

        # Group by exact waveform length so mel STFTs can also run batched without
        # altering center=True reflect padding at the clip boundaries.
        by_wav_len = {}
        for index, audio in enumerate(audios):
            arr = np.asarray(audio, dtype=np.float32)
            by_wav_len.setdefault(arr.shape[0], []).append((index, arr))

        by_pad_frames = {}
        mel_dev_type = torch.device(self.device).type if self.device is not None else "cpu"
        with torch.no_grad():
            for wav_len, group in by_wav_len.items():
                stacked = np.stack([arr for _, arr in group], axis=0)
                wav_tensor = torch.from_numpy(stacked).to(
                    device=self.device, dtype=torch.float32
                )
                with autocast_context(mel_dev_type, enabled=False):
                    mels = self.mel_extractor(wav_tensor)
                n_frames = mels.shape[-1]
                pad_right = 32 * ((n_frames - 1) // 32 + 1) - n_frames
                if pad_right > 0:
                    pad_mode = "reflect" if pad_right < n_frames else "replicate"
                    mels = F.pad(mels, (0, pad_right), mode=pad_mode)
                pad_frames = mels.shape[-1]
                bucket = by_pad_frames.setdefault(pad_frames, [])
                for j, (orig_idx, _) in enumerate(group):
                    bucket.append((orig_idx, n_frames, mels[j : j + 1]))

            outputs = [None] * len(audios)
            for pad_frames, bucket in by_pad_frames.items():
                sub_limit = max(1, min(max_batch_size, max_batch_frames // max(1, pad_frames)))
                for start in range(0, len(bucket), sub_limit):
                    chunk = bucket[start : start + sub_limit]
                    mel_batch = torch.cat([m for _, _, m in chunk], dim=0)
                    hidden = self.mel2hidden(mel_batch)
                    lengths = [n for _, n, _ in chunk]
                    f0s = self._decode_hidden_batch(hidden, lengths, thred=thred)
                    for (orig_idx, _, _), f0 in zip(chunk, f0s):
                        outputs[orig_idx] = f0

        return outputs

    def to_local_average_cents(self, salience, thred=0.05, center=None):
        """
        Converts salience to local average cents.

        Args:
            salience (np.ndarray): Salience values.
            thred (float, optional): Threshold for salience. Defaults to 0.05.
        """
        if center is None:
            center = np.argmax(salience, axis=1)
        else:
            center = np.asarray(center, dtype=np.int64)
            if center.shape != (salience.shape[0],):
                raise ValueError("Pitch decoder returned an invalid shape.")
            center = np.clip(center, 0, salience.shape[1] - 1)
        salience = np.pad(salience, ((0, 0), (4, 4)))
        center += 4
        offsets = np.arange(-4, 5)
        idx = center[:, None] + offsets[None, :]
        local_salience = salience[np.arange(salience.shape[0])[:, None], idx]
        product_sum = np.sum(local_salience * self.cents_mapping[idx], axis=1)
        weight_sum = np.sum(local_salience, axis=1)
        devided = product_sum / weight_sum
        maxx = np.max(salience, axis=1)
        devided[maxx <= thred] = 0
        return devided


class BiGRU(nn.Module):
    """
    A bidirectional GRU layer.

    Args:
        input_features (int): Number of input features.
        hidden_features (int): Number of hidden features.
        num_layers (int): Number of GRU layers.
    """

    def __init__(self, input_features, hidden_features, num_layers):
        super(BiGRU, self).__init__()
        self.gru = nn.GRU(
            input_features,
            hidden_features,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x):
        return self.gru(x)[0]
