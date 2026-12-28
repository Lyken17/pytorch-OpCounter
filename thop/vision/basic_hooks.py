import argparse
import logging
from math import prod
from .calc_func import *
import torch
import torch.nn as nn
from torch.nn.modules.conv import _ConvNd

multiply_adds = 1


def count_parameters(m, x, y):
    total_params = 0
    for p in m.parameters():
        total_params += torch.DoubleTensor([p.numel()])
    m.total_params[0] = calculate_parameters(m.parameters())


def zero_ops(m, x, y):
    m.total_ops += calculate_zero_ops()


def count_convNd(m: _ConvNd, x, y: torch.Tensor):
    x = x[0]

    kernel_ops = torch.zeros(m.weight.size()[2:]).numel()  # Kw x Kh
    bias_ops = 1 if m.bias is not None else 0

    m.total_ops += calculate_conv2d_flops(
        input_size = list(x.shape),
        output_size = list(y.shape),
        kernel_size = list(m.weight.shape),
        groups = m.groups,
        bias = m.bias
    )
    # N x Cout x H x W x  (Cin x Kw x Kh + bias)
    # m.total_ops += calculate_conv(
    #     bias_ops,
    #     torch.zeros(m.weight.size()[2:]).numel(),
    #     y.nelement(),
    #     m.in_channels,
    #     m.groups,
    # )


def count_convNd_ver2(m: _ConvNd, x, y: torch.Tensor):
    x = x[0]

    # N x H x W (exclude Cout)
    output_size = torch.zeros((y.size()[:1] + y.size()[2:])).numel()
    # # Cout x Cin x Kw x Kh
    # kernel_ops = m.weight.nelement()
    # if m.bias is not None:
    #     # Cout x 1
    #     kernel_ops += + m.bias.nelement()
    # # x N x H x W x Cout x (Cin x Kw x Kh + bias)
    # m.total_ops += torch.DoubleTensor([int(output_size * kernel_ops)])
    m.total_ops += calculate_conv(m.bias.nelement(), m.weight.nelement(), output_size)


def count_normalization(m, x, y):
    """Estimate logical normalization FLOPs / 2; see README's counting rules."""
    x = x[0]
    numel = x.numel()
    if numel == 0:
        return

    if isinstance(m, nn.LayerNorm):
        input_stats = True
        groups = numel // prod(m.normalized_shape)
    elif isinstance(m, nn.modules.instancenorm._InstanceNorm):
        input_stats = m.training or not m.track_running_stats
        spatial_dims = m._get_no_batch_dim() - 1
        groups = numel // prod(x.shape[-spatial_dims:])
    else:  # BatchNorm / SyncBatchNorm use batch statistics if buffers are absent.
        input_stats = m.training or (m.running_mean is None and m.running_var is None)
        groups = x.shape[1]

    affine_ops = int(m.weight is not None) + int(m.bias is not None)
    # Center and scale each element, treating a stored inverse std as precomputed.
    flops = (2 + affine_ops) * numel
    if input_stats:
        # Two-pass mean/variance, reusing centered values: 5N + 2G FLOPs
        # before affine, including epsilon addition and sqrt for each group.
        flops += 3 * numel + 2 * groups
    m.total_ops += flops / 2


def count_prelu(m, x, y):
    x = x[0]

    nelements = x.numel()
    if not m.training:
        m.total_ops += calculate_relu(nelements)


def count_relu(m, x, y):
    x = x[0]

    nelements = x.numel()

    m.total_ops += calculate_relu_flops(list(x.shape))


def count_softmax(m, x, y):
    x = x[0]
    nfeatures = x.size()[m.dim]
    batch_size = x.numel() // nfeatures

    m.total_ops += calculate_softmax(batch_size, nfeatures)


def count_avgpool(m, x, y):
    # total_add = torch.prod(torch.Tensor([m.kernel_size]))
    # total_div = 1
    # kernel_ops = total_add + total_div
    num_elements = y.numel()
    m.total_ops += calculate_avgpool(num_elements)


def count_adap_avgpool(m, x, y):
    kernel = torch.div(
        torch.DoubleTensor([*(x[0].shape[2:])]), 
        torch.DoubleTensor([*(y.shape[2:])])
    )
    total_add = torch.prod(kernel)
    num_elements = y.numel()
    m.total_ops += calculate_adaptive_avg(total_add, num_elements)


# TODO: verify the accuracy
def count_upsample(m, x, y):
    if m.mode not in (
        "nearest",
        "linear",
        "bilinear",
        "bicubic",
    ):  # "trilinear"
        logging.warning("mode %s is not implemented yet, take it a zero op" % m.mode)
        m.total_ops += 0
    else:
        x = x[0]
        m.total_ops += calculate_upsample(m.mode, y.nelement())


# nn.Linear
def count_linear(m, x, y):
    # per output element
    total_mul = m.in_features
    # total_add = m.in_features - 1
    # total_add += 1 if m.bias is not None else 0
    num_elements = y.numel()

    m.total_ops += calculate_linear(total_mul, num_elements)


def count_multihead_attention(m, x, y):
    """Count Q/K/V and output projections plus both dense attention products."""
    query, key, value = x[:3]
    dim = m.embed_dim
    seq_axis = 1 if m.batch_first and query.ndim == 3 else 0
    source = key.size(seq_axis) + int(m.bias_k is not None) + int(m.add_zero_attn)
    projections = (query.numel() + key.numel() + value.numel() + y[0].numel()) * dim
    m.total_ops += projections + 2 * query.numel() * source
