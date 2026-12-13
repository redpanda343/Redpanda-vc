import math
import torch
from typing import Optional
from torch.nn.utils import parametrize


def _set_conv_weight(m, weight):
    """Assign weight to a Conv module (including weight_norm) and zero its bias."""
    with torch.no_grad():
        if parametrize.is_parametrized(m, "weight"):
            # Reassign through right_inverse so weight_g (original0) matches the
            # target scale, while keeping ||weight_v|| >= 1.0 so small-fan layers
            # do not amplify weight_v gradients by g / ||weight_v||.
            m.weight = weight
            plist = m.parametrizations.weight
            if (
                len(plist) == 1
                and hasattr(plist, "original0")
                and hasattr(plist, "original1")
                and plist[0].__class__.__name__ == "_WeightNorm"
            ):
                plist.original1.div_(plist.original0.clamp(min=1e-12, max=1.0))
        else:
            m.weight.copy_(weight)
        if m.bias is not None:
            m.bias.zero_()


def init_weights(m, mean=0.0, std=0.01):
    """
    Initialize the weights of a module.

    Args:
        m: The module to initialize.
        mean: The mean of the normal distribution.
        std: The standard deviation of the normal distribution.
    """
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        _set_conv_weight(m, torch.empty_like(m.weight).normal_(mean, std))


def init_kaiming_weights(m, negative_slope=0.1, nonlinearity="leaky_relu"):
    """Variance-preserving initialization for trunk Conv1d and ConvTranspose1d layers."""
    if isinstance(m, torch.nn.ConvTranspose1d):
        gain = torch.nn.init.calculate_gain(nonlinearity, negative_slope)
        fan_in = (m.in_channels / m.groups) * (m.kernel_size[0] / m.stride[0])
        weight = torch.empty_like(m.weight).normal_(0.0, gain / math.sqrt(fan_in))
        _set_conv_weight(m, weight)
    elif isinstance(m, torch.nn.Conv1d):
        weight = torch.empty_like(m.weight)
        torch.nn.init.kaiming_normal_(
            weight, a=negative_slope, mode="fan_in", nonlinearity=nonlinearity
        )
        _set_conv_weight(m, weight)


class _LeakyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, negative_slope):
        y = torch.nn.functional.leaky_relu(x, negative_slope)
        ctx.negative_slope = negative_slope
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return (
            torch.ops.aten.leaky_relu_backward(grad, y, ctx.negative_slope, True),
            None,
        )


def leaky_relu(x: torch.Tensor, negative_slope: float):
    if torch.is_grad_enabled() and x.requires_grad:
        return _LeakyReLU.apply(x, negative_slope)
    return torch.nn.functional.leaky_relu(x, negative_slope)


def get_padding(kernel_size, dilation=1):
    """
    Calculate the padding needed for a convolution.

    Args:
        kernel_size: The size of the kernel.
        dilation: The dilation of the convolution.
    """
    return int((kernel_size * dilation - dilation) / 2)


def convert_pad_shape(pad_shape):
    """
    Convert the pad shape to a list of integers.

    Args:
        pad_shape: The pad shape..
    """
    return torch.tensor(pad_shape).flip(0).reshape(-1).int().tolist()


def slice_segments(
    x: torch.Tensor, ids_str: torch.Tensor, segment_size: int = 4, dim: int = 3
):
    """
    Slice segments from a tensor, handling tensors with different numbers of dimensions.

    Args:
        x (torch.Tensor): The tensor to slice.
        ids_str (torch.Tensor): The starting indices of the segments.
        segment_size (int, optional): The size of each segment. Defaults to 4.
        dim (int, optional): The dimension to slice across (2D or 3D tensors). Defaults to 3.
    """
    offsets = torch.arange(segment_size, device=x.device)
    if dim == 2:
        return x.gather(1, ids_str.view(-1, 1) + offsets)
    index = ids_str.view(-1, 1, 1) + offsets
    return x.gather(2, index.expand(x.size(0), x.size(1), segment_size))


def rand_slice_segments(x, x_lengths=None, segment_size=4):
    """
    Randomly slice segments from a tensor.

    Args:
        x: The tensor to slice.
        x_lengths: The lengths of the sequences.
        segment_size: The size of each segment.
    """
    b, d, t = x.size()
    if x_lengths is None:
        x_lengths = t
    ids_str_max = x_lengths - segment_size + 1
    ids_str = (
        torch.rand([b]).to(device=x.device, non_blocking=True) * ids_str_max
    ).to(dtype=torch.long)
    ret = slice_segments(x, ids_str, segment_size, dim=3)
    return ret, ids_str


def fused_add_tanh_sigmoid_multiply(input_a, input_b, n_channels):
    """
    Fused add tanh sigmoid multiply operation.

    Args:
        input_a: The first input tensor.
        input_b: The second input tensor.
        n_channels: The number of channels.
    """
    n_channels_int = n_channels[0]
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_channels_int, :])
    s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
    acts = t_act * s_act
    return acts


def sequence_mask(length: torch.Tensor, max_length: Optional[int] = None):
    """
    Generate a sequence mask.

    Args:
        length: The lengths of the sequences.
        max_length: The maximum length of the sequences.
    """
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


def grad_norm(parameters, norm_type: float = 2.0):
    """
    Calculates norm of parameter gradients

    Args:
        parameters: The list of parameters to clip.
        norm_type: The type of norm to use for clipping.
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]

    gradients = [p.grad.detach() for p in parameters if p.grad is not None]
    if not gradients:
        return 0.0

    total_norm = torch.nn.utils.get_total_norm(
        gradients,
        norm_type=float(norm_type),
        foreach=None,
    )
    return total_norm
