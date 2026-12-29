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


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("inference", [False, True])
def test_layernorm_overridden_forward(backend, inference):
    class FloatNorm(nn.LayerNorm):
        def forward(self, x):
            y = nn.functional.layer_norm(
                x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps
            )
            return y.to(x.dtype)

    class Bypass(nn.LayerNorm):
        def forward(self, x):
            return x

    def custom(module, inputs, output):
        module.total_ops += 7

    model = nn.Sequential(FloatNorm(128), Bypass(128))
    inputs = (torch.ones(1, 128, 128, dtype=torch.bfloat16),)
    opts = {"backend": backend, "verbose": False}
    # One GLM indexer normalization costs 7 * 16,384 / 2 + 128 MACs.
    with torch.inference_mode(inference):
        assert profile(model, inputs, ret_layer_info=True, **opts) == (
            57_472, 512, {"0": (57_472, 256, {}), "1": (0, 256, {})}
        )
        assert profile(model, inputs, custom_ops={FloatNorm: custom}, **opts) == (7, 512)


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("inference", [False, True])
def test_functional_layer_norm_ownership(backend, inference):
    class Inherited(nn.LayerNorm):
        pass

    class Norms(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = Inherited(4)
            self.bias = nn.Parameter(torch.ones(3, 4))

        def forward(self, x):
            x = self.norm(x)
            x = nn.functional.layer_norm(x, (4,))
            x, _, _ = torch.native_layer_norm(x, (4,), self.norm.weight, None, 1e-5)
            return torch.layer_norm(input=x, normalized_shape=(3, 4), bias=self.bias)

    inputs = (torch.ones(2, 3, 4),)
    model = Norms()
    # The inherited module owns 90 MACs. The functional calls add 66, 78 and 74.
    with torch.inference_mode(inference):
        assert profile(model, inputs, backend=backend, verbose=False) == (308, 20)
        if backend == "ModuleHook":
            assert profile(model, inputs, count_functional=False, verbose=False) == (90, 20)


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


def test_glm_loop_rms_norm(profiler, monkeypatch):
    # Exercise the decomposed GLM rule even on Transformers releases without glm_loop.
    class GlmLoopRMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))

        def forward(self, x):
            scale = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
            return self.weight * (x * scale)

    norm = GlmLoopRMSNorm()
    inputs = (torch.ones(2, 3, 4),)
    # A matching class name outside Transformers must not trigger this rule.
    assert profiler(norm, inputs, verbose=False) == (0, 4)
    monkeypatch.setattr(GlmLoopRMSNorm, "__module__", "transformers.models.glm_loop.modeling_glm_loop")
    # Two calls each cost 2 * 24 + 6 MACs, with one shared weight.
    assert profiler(nn.Sequential(norm, norm), inputs, verbose=False) == (108, 4)


@pytest.mark.skipif(not hasattr(nn.functional, "rms_norm"), reason="Requires functional RMSNorm")
@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_functional_rms_norm_ownership(backend, mode):
    class Gates(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(4)
            self.weight = nn.Parameter(torch.ones(3, 4))

        def forward(self, x):
            x = self.norm(x)
            x = nn.functional.rms_norm(x, (4,))
            return torch.rms_norm(input=x, normalized_shape=(3, 4), weight=self.weight)

    def custom(module, inputs, output):
        module.total_ops += 7

    model = nn.Sequential(Gates())
    inputs = (torch.ones(2, 3, 4),)
    opts = {"backend": backend, "verbose": False}
    # The child owns 54 MACs. Its parent adds the two functional calls (42 and 50).
    with mode():
        assert profile(model, inputs, **opts) == (146, 16)
        assert profile(model, inputs, ret_layer_info=True, **opts) == (
            146, 16, {"0": (146, 16, {"norm": (54, 4, {})})}
        )
        assert profile(model, inputs, custom_ops={Gates: custom}, **opts) == (7, 16)
        if backend == "ModuleHook":
            assert profile(model, inputs, count_functional=False, **opts) == (54, 16)


@pytest.mark.skipif(not hasattr(torch.ops.aten, "rms_norm"), reason="Requires aten.rms_norm")
@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_rms_norm_context_is_local_to_the_call(backend):
    class Block(nn.Module):
        def forward(self, x):
            with torch.inference_mode(False), torch.no_grad():
                y = torch.ops.aten.rms_norm(x, [4])
                with pytest.raises(RuntimeError):
                    torch.ops.aten.rms_norm.default(input=y, normalized_shape=[5])
                return y.square().mean(-1)

    inputs = (torch.ones(2, 4),)
    with torch.inference_mode():
        # Only the first call normalizes two groups of four elements.
        assert profile(Block(), inputs, backend=backend, verbose=False) == (14, 0)
