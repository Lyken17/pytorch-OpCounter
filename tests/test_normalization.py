"""Logical normalization FLOPs / 2, including input statistics when needed."""

import pytest
import torch
from torch import nn

from thop import profile


BATCH_NORMS = [
    (nn.BatchNorm1d, (2, 3, 4)),
    (nn.BatchNorm2d, (2, 3, 2, 2)),
    (nn.BatchNorm3d, (2, 3, 1, 2, 2)),
    (nn.SyncBatchNorm, (2, 3, 4)),
]


@pytest.mark.parametrize("kind,shape", BATCH_NORMS)
@pytest.mark.parametrize("affine,expected", [(False, 24), (True, 48)])
def test_batchnorm_running_statistics(profiler, kind, shape, affine, expected):
    model = kind(3, affine=affine)
    state = {name: value.clone() for name, value in model.state_dict().items()}
    macs, params = profiler(model, (torch.ones(shape),), verbose=False)
    # 24 centerings + 24 scalings; affine adds 24 multiplies and 24 adds.
    assert macs == expected
    assert params == (6 if affine else 0)
    assert model.training
    assert all(torch.equal(value, state[name]) for name, value in model.state_dict().items())


@pytest.mark.parametrize("kind,shape", BATCH_NORMS)
@pytest.mark.parametrize("affine,expected", [(False, 63), (True, 87)])
def test_batchnorm_input_statistics(profiler, kind, shape, affine, expected):
    model = kind(3, affine=affine, track_running_stats=False)
    # Three groups of eight: each costs 8 mean + 8 center + 16 variance
    # + 2 epsilon/sqrt + 8 normalize = 42 FLOPs, before affine.
    assert profiler(model, (torch.ones(shape),), verbose=False)[0] == expected


def test_batchnorm_missing_buffers_uses_input_statistics(profiler):
    model = nn.BatchNorm1d(3, affine=False)
    model.running_mean = model.running_var = None
    assert profiler(model, (torch.ones(2, 3, 4),), verbose=False) == (63, 0)


@pytest.mark.parametrize(
    "shape,normalized_shape,options,expected",
    [
        ((2, 3, 4), 4, {"elementwise_affine": False}, 66),
        ((2, 3, 4), 4, {}, 90),
        ((2, 3, 4), 4, {"bias": False}, 78),
        ((2, 3, 4), (3, 4), {"elementwise_affine": False}, 62),
        ((2, 3, 4), (3, 4), {}, 86),
        ((1, 3), 3, {"elementwise_affine": False}, 8.5),
        ((1, 3), 3, {}, 11.5),
        ((1, 3), 3, {"bias": False}, 10),
        ((1, 1), 1, {"elementwise_affine": False}, 3.5),
    ],
)
def test_layernorm_reduction_groups(profiler, shape, normalized_shape, options, expected):
    model = nn.LayerNorm(normalized_shape, **options)
    # A four-element group costs 4 mean + 4 center + 8 variance
    # + 2 epsilon/sqrt + 4 normalize = 22 FLOPs (30 with full affine).
    actual, params = profiler(model, (torch.ones(shape),), verbose=False)
    assert actual == expected
    assert params == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize(
    "kind,shape,stored,input_only,input_affine",
    [
        (nn.InstanceNorm1d, (2, 3, 4), 24, 66, 90),
        (nn.InstanceNorm2d, (2, 3, 2, 2), 24, 66, 90),
        (nn.InstanceNorm3d, (2, 3, 1, 2, 2), 24, 66, 90),
        (nn.InstanceNorm1d, (3, 4), 12, 33, 45),
        (nn.InstanceNorm2d, (3, 2, 2), 12, 33, 45),
        (nn.InstanceNorm3d, (3, 1, 2, 2), 12, 33, 45),
    ],
)
@pytest.mark.parametrize("track_running_stats", [False, True])
@pytest.mark.parametrize("affine", [False, True])
def test_instancenorm_statistics(
    profiler, kind, shape, stored, input_only, input_affine, track_running_stats, affine
):
    model = kind(3, affine=affine, track_running_stats=track_running_stats)
    if track_running_stats:
        expected = stored * (2 if affine else 1)
    else:
        expected = input_affine if affine else input_only
    actual, params = profiler(model, (torch.ones(shape),), verbose=False)
    assert actual == expected
    assert params == (6 if affine else 0)


@pytest.mark.parametrize("parameter", ["weight", "bias"])
def test_affine_parameters_are_counted_independently(profiler, parameter):
    model = nn.BatchNorm1d(3)
    setattr(model, parameter, None)
    assert profiler(model, (torch.ones(2, 3, 4),), verbose=False) == (36, 3)


@pytest.mark.parametrize("kind", [nn.BatchNorm1d, nn.LayerNorm])
def test_empty_normalization(profiler, kind):
    model = kind(4)
    assert profiler(model, (torch.ones(0, 4),), verbose=False) == (0, 8)


def test_mixed_normalization_layer_report():
    model = nn.Sequential(nn.BatchNorm1d(3, affine=False), nn.LayerNorm(4))
    assert profile(model, (torch.ones(2, 3, 4),), verbose=False, ret_layer_info=True) == (
        114, 8, {"0": (24, 0, {}), "1": (90, 8, {})}
    )


@pytest.mark.skipif(not hasattr(nn, "RMSNorm"), reason="Requires torch.nn.RMSNorm")
@pytest.mark.parametrize(
    "shape, normalized_shape, affine, expected",
    [
        ((2, 3, 4), 4, True, (54, 4)),
        ((2, 3, 4), (3, 4), True, (50, 12)),
        ((2, 3, 4), (3, 4), False, (38, 0)),
        ((3,), 3, False, (5.5, 0)),
        ((0, 4), 4, True, (0, 4)),
    ],
)
def test_rms_norm(profiler, shape, normalized_shape, affine, expected):
    model = nn.RMSNorm(normalized_shape, elementwise_affine=affine)
    assert profiler(model, (torch.ones(shape),), verbose=False) == expected
