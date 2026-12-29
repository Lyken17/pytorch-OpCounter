"""Dense MAC counts exclude separate bias additions; legacy names stay usable."""

from functools import partial

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from thop import profile, profile_origin
from thop.vision.calc_func import calculate_conv_macs, calculate_conv2d_flops


@pytest.mark.parametrize("addition", ["operator", "inplace", "torch"])
@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode", "origin"])
def test_issue_221_residual_additions(backend, addition):
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 2, 1, bias=False)

        def forward(self, x):
            out = self.conv(x)
            if addition == "inplace":
                out += x
                return out
            if addition == "torch":
                return torch.add(out, x)
            return out + x

    profiler = profile_origin if backend == "origin" else partial(profile, backend=backend)
    # Dispatch adds 32 scalar additions / 2 to the 64 convolution MACs.
    expected = 80 if backend == "TorchDispatchMode" else 64
    assert profiler(Residual(), (torch.ones(1, 2, 4, 4),), verbose=False) == (expected, 4)


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_issue_221_resnet_basic_block(backend):
    resnet = pytest.importorskip("torchvision.models.resnet")
    block = resnet.BasicBlock(2, 2)
    # Two 3x3 convolutions (576 each) and two affine evaluation BatchNorms
    # (64 each), plus 16 MAC-equivalents for the residual sum in dispatch.
    expected = 1296 if backend == "TorchDispatchMode" else 1280
    assert profile(block, (torch.ones(1, 2, 4, 4),), backend=backend, verbose=False) == (expected, 80)


@pytest.mark.parametrize(
    "inputs,outputs,weights,groups,expected",
    [
        ([1, 3, 6, 6], [1, 5, 4, 4], [5, 3, 3, 3], 1, 2160),
        ([3, 6, 6], [5, 4, 4], [5, 3, 3, 3], 1, 2160),
        ([2, 4, 9], [2, 6, 7], [6, 2, 3], 2, 504),
        ([4, 9], [6, 7], [6, 2, 3], 2, 252),
        ([1, 2, 5, 5, 5], [1, 4, 3, 3, 3], [4, 2, 3, 3, 3], 1, 5832),
        ([1, 3, 6, 6], [1, 3, 4, 4], [3, 1, 3, 3], 3, 432),
    ],
)
def test_calculate_conv_macs(inputs, outputs, weights, groups, expected):
    assert calculate_conv_macs(inputs, outputs, weights, groups) == expected


@pytest.mark.parametrize("bias", [False, True, torch.ones(5)])
def test_legacy_conv_flops_name_preserves_call_and_value(bias):
    with pytest.warns(DeprecationWarning, match="calculate_conv_macs"):
        assert calculate_conv2d_flops([1, 3, 6, 6], [1, 5, 4, 4], [5, 3, 3, 3], 1, bias) == 2160
    with pytest.warns(DeprecationWarning, match="calculate_conv_macs"):
        assert calculate_conv2d_flops(
            input_size=[1, 3, 6, 6], output_size=[1, 5, 4, 4],
            kernel_size=[5, 3, 3, 3], groups=1, bias=bias,
        ) == 2160


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize(
    "factory,shape,expected,weights,bias_params",
    [
        (lambda bias: nn.Conv1d(4, 6, 3, groups=2, bias=bias), (2, 4, 9), 504, 36, 6),
        (lambda bias: nn.Conv2d(3, 5, 3, bias=bias), (1, 3, 6, 6), 2160, 135, 5),
        (lambda bias: nn.Conv3d(2, 4, 3, bias=bias), (1, 2, 5, 5, 5), 5832, 216, 4),
        (lambda bias: nn.Linear(3, 5, bias=bias), (2, 7, 3), 210, 15, 5),
    ],
)
def test_dense_bias_changes_parameters_not_macs(
    profiler, wrapped, bias, factory, shape, expected, weights, bias_params
):
    model = factory(bias)
    if wrapped:
        model = nn.Sequential(model)
    assert profiler(model, (torch.ones(shape),), verbose=False) == (
        expected, weights + (bias_params if bias else 0)
    )


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("kind", ["linear", "matmul", "addmm"])
@pytest.mark.parametrize("bias", [False, True])
def test_functional_dense_bias_uses_same_convention(kind, bias, backend):
    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(5, 3))
            self.bias = nn.Parameter(torch.ones(5)) if bias else None

        def forward(self, x):
            if kind == "linear":
                return F.linear(x, self.weight, self.bias)
            if kind == "addmm":
                offset = self.bias if self.bias is not None else x.new_zeros(5)
                return torch.addmm(offset, x.reshape(-1, 3), self.weight.T)
            result = x @ self.weight.T
            return result + self.bias if self.bias is not None else result

    assert profile(Dense(), (torch.ones(2, 7, 3),), verbose=False, backend=backend) == (
        210, 20 if bias else 15
    )


def test_issue_231_bias_additions_are_not_macs():
    model = nn.Sequential(nn.Conv2d(3, 5, 3, bias=True))
    x = torch.ones(1, 3, 6, 6)
    output = model(x)
    macs, params = profile(model, (x,), verbose=False)
    assert output.shape == (1, 5, 4, 4)
    assert (macs, params) == (2160, 140)
    # 80 outputs, each with 27 multiplications and 26 reduction additions.
    assert output.numel() == 80  # Separate bias additions.
    assert output.numel() * (27 + 26 + 1) == 4320  # Direct scalar FLOPs.
    assert 2 * macs + output.numel() == 4400  # Two-FLOPs-per-MAC convention + bias.
