import torch

from shared.tpu import autocast_context, is_tpu_device


class LayerNorm(torch.nn.Module):
    """
    Layer normalization module.

    Args:
        channels (int): Number of channels.
        eps (float, optional): Epsilon value for numerical stability. Defaults to 1e-5.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = torch.nn.Parameter(torch.ones(channels))
        self.beta = torch.nn.Parameter(torch.zeros(channels))

    def _tpu_layer_norm(self, x):
        # TorchTPU can lower native LayerNorm to an invalid mixed BF16/FP32
        # multiply. Keep both the reduction and affine transform in FP32.
        with autocast_context(x.device.type, enabled=False):
            values = x.float()
            centered = values - values.mean(dim=-1, keepdim=True)
            variance = centered.square().mean(dim=-1, keepdim=True)
            normalized = centered * torch.rsqrt(variance + self.eps)
            output = normalized * self.gamma.float() + self.beta.float()
        return output.to(x.dtype)

    def forward(self, x):
        # Transpose to (batch_size, time_steps, channels) for layer_norm
        x = x.transpose(1, -1)
        if not torch.jit.is_scripting():
            if is_tpu_device(x.device):
                return self._tpu_layer_norm(x).transpose(1, -1)
        x = torch.nn.functional.layer_norm(
            x, (self.channels,), self.gamma, self.beta, self.eps
        )
        # Transpose back to (batch_size, channels, time_steps)
        return x.transpose(1, -1)
