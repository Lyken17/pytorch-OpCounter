import torch
import numpy as np
import warnings

def l_prod(in_list):
    res = 1
    for _ in in_list:
        res *= _
    return res

def l_sum(in_list):
    res = 0
    for _ in in_list:
        res += _
    return res


def calculate_parameters(param_list):
    total_params = 0
    for p in param_list:
        total_params += torch.DoubleTensor([p.nelement()])
    return total_params


def calculate_zero_ops():
    return torch.DoubleTensor([int(0)])

def calculate_conv_macs(input_size: list, output_size: list, kernel_size: list, groups: int):
    """Estimate dense convolution MACs, excluding separate bias additions.

    kernel_size is the full weight shape, including output/input channels.
    Spatial dimensions can be 1D, 2D or 3D; inputs may be unbatched.
    """
    # Channels immediately precede the spatial axes, with or without a batch.
    spatial = kernel_size[2:]
    in_c = input_size[-len(spatial) - 1]
    return l_prod(output_size) * (in_c // groups) * l_prod(spatial)


def calculate_conv2d_flops(input_size: list, output_size: list, kernel_size: list, groups: int, bias: bool = False):
    """Deprecated MAC-counting name; bias remains ignored for compatibility."""
    warnings.warn(
        "calculate_conv2d_flops returns MACs, not FLOPs; use calculate_conv_macs. "
        "Separate bias additions are excluded.",
        DeprecationWarning,
        stacklevel=2,
    )
    return calculate_conv_macs(input_size, output_size, kernel_size, groups)


def calculate_conv(bias, kernel_size, output_size, in_channel, group):
    warnings.warn("This API is being deprecated.")
    """inputs are all numbers!"""
    return torch.DoubleTensor([output_size * (in_channel / group * kernel_size + bias)])


def calculate_norm(input_size):
    """input is a number not a array or tensor"""
    return torch.DoubleTensor([2 * input_size])


def normalization_macs(numel, weight, bias, input_stats, groups):
    """Logical FLOPs / 2, shared by module and operator counters."""
    if not numel:
        return 0
    affine_ops = int(weight is not None) + int(bias is not None)
    # Center and scale each element, treating a stored inverse std as precomputed.
    flops = (2 + affine_ops) * numel
    if input_stats:
        # Two-pass mean/variance reuse centered values, plus epsilon and sqrt.
        flops += 3 * numel + 2 * groups
    return flops / 2


def layer_norm_macs(x, normalized_shape, weight=None, bias=None):
    """One normalization group per index outside the normalized dimensions."""
    groups = l_prod(x.shape[:-len(normalized_shape)])
    return normalization_macs(x.numel(), weight, bias, True, groups)


def rms_norm_macs(numel, weight, groups):
    """Count squares, means, normalization and optional learned scaling."""
    if not numel:
        return 0
    # Each group also needs one epsilon addition and one reciprocal square root.
    return (3 + int(weight is not None)) * numel / 2 + groups


def calculate_relu_flops(input_size):
    # x[x < 0] = 0
    return 0
    

def calculate_relu(input_size: torch.Tensor):
    warnings.warn("This API is being deprecated")
    return torch.DoubleTensor([int(input_size)])


def calculate_softmax(batch_size, nfeatures):
    total_exp = nfeatures
    total_add = nfeatures - 1
    total_div = nfeatures
    total_ops = batch_size * (total_exp + total_add + total_div)
    return torch.DoubleTensor([int(total_ops)])


def calculate_avgpool(input_size):
    return torch.DoubleTensor([int(input_size)])


def calculate_adaptive_avg(kernel_size, output_size):
    total_div = 1
    kernel_op = kernel_size + total_div
    return torch.DoubleTensor([int(kernel_op * output_size)])


def calculate_upsample(mode: str, output_size):
    total_ops = output_size
    if mode == "linear":
        total_ops *= 5
    elif mode == "bilinear":
        total_ops *= 11
    elif mode == "bicubic":
        ops_solve_A = 224  # 128 muls + 96 adds
        ops_solve_p = 35  # 16 muls + 12 adds + 4 muls + 3 adds
        total_ops *= ops_solve_A + ops_solve_p
    elif mode == "trilinear":
        total_ops *= 13 * 2 + 5
    return torch.DoubleTensor([int(total_ops)])


def calculate_linear(in_feature, num_elements):
    return torch.DoubleTensor([int(in_feature * num_elements)])


def counter_matmul(input_size, output_size):
    input_size = np.array(input_size)
    output_size = np.array(output_size)
    return np.prod(input_size) * output_size[-1]


def counter_mul(input_size):
    return input_size


def counter_pow(input_size):
    return input_size


def counter_sqrt(input_size):
    return input_size


def counter_div(input_size):
    return input_size
