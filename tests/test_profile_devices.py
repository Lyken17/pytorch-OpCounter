"""Profiling must not introduce registered counter buffers on another device."""

import pytest
import torch
from torch import nn


@pytest.fixture(params=[
    pytest.param(("cpu", torch.float32), id="cpu-fp32"),
    pytest.param(("cuda", torch.float32), id="cuda-fp32", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
    pytest.param(("cuda", torch.float16), id="cuda-fp16", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA hardware required")),
])
def placement(request):
    device, dtype = request.param
    return {"device": device, "dtype": dtype}


@pytest.mark.skipif(not hasattr(nn, "RMSNorm"), reason="Requires torch.nn.RMSNorm")
def test_rms_norm_on_device(profiler, placement):
    # CUDA can fuse this while CPU can decompose it into a mean and pointwise ops.
    model = nn.RMSNorm(128, **placement)
    x = torch.ones(2, 3, 128, **placement)
    assert profiler(model, (x,), verbose=False) == (6 * (2 * 128 + 1), 128)


def snapshot(model):
    return {
        "buffers": {name: (b, b.clone()) for name, b in model.named_buffers()},
        "state_keys": list(model.state_dict()),
        "training": {m: m.training for m in model.modules()},
        "hooks": {m: (dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in model.modules()},
    }


def assert_restored(model, before):
    assert list(model.state_dict()) == before["state_keys"]
    assert {m: m.training for m in model.modules()} == before["training"]
    assert {m: (dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in model.modules()} == before["hooks"]
    buffers = dict(model.named_buffers())
    assert buffers.keys() == before["buffers"].keys()
    for name, (original, value) in before["buffers"].items():
        assert buffers[name] is original
        assert buffers[name].device == value.device
        assert torch.equal(buffers[name], value)


class DeviceChecked(nn.Module):
    def __init__(self, **placement):
        super().__init__()
        self.register_buffer("offset", torch.ones(4, **placement))
        self.fail = False
        self.resize(4)

    def resize(self, width):
        placement = {"device": self.offset.device, "dtype": self.offset.dtype}
        self.linear = nn.Linear(4, width, **placement)
        self.norm = nn.BatchNorm1d(width, **placement)
        self.offset = self.offset.new_ones(width)
        self.eval()

    def forward(self, x):
        # Check during forward, when the old implementation exposed CPU counters.
        assert all(b.device == x.device for b in self.buffers())
        assert all("total_ops" not in m._buffers and "total_params" not in m._buffers for m in self.modules())
        result = self.norm(self.linear(x)) + self.offset
        if self.fail:
            raise ValueError("forward failed after layers")
        return result


@pytest.mark.parametrize("fail", [False, True])
def test_buffers_preserved_during_and_after_forward(profiler, placement, fail):
    model = DeviceChecked(**placement)
    x = torch.ones(2, 4, **placement)
    with torch.no_grad():
        expected = model(x)
    before = snapshot(model)
    model.fail = fail
    if fail:
        with pytest.raises(ValueError, match="forward failed after layers"):
            profiler(model, (x,), verbose=False)
    else:
        assert profiler(model, (x,), verbose=False) == (48, 28)
    assert_restored(model, before)
    model.fail = False
    with torch.no_grad():
        torch.testing.assert_close(model(x), expected)


def test_repeated_profiling_after_pruning(profiler, placement):
    model = DeviceChecked(**placement)
    x = torch.ones(2, 4, **placement)
    for width, expected in [(4, (48, 28)), (3, (36, 21)), (2, (24, 14))]:
        model.resize(width)
        before = snapshot(model)
        for _ in range(2):
            assert profiler(model, (x,), verbose=False) == expected
            assert_restored(model, before)
            with torch.no_grad():
                assert model(x).shape == (2, width)


@pytest.mark.parametrize("fail", [False, True])
def test_existing_counter_buffers_keep_identity_and_device(profiler, placement, fail):
    model = nn.Linear(4, 3, **placement).eval()
    model.register_buffer("total_ops", torch.tensor([7.0], **placement))
    model.register_buffer("total_params", torch.tensor([11.0], **placement))
    before = snapshot(model)

    def failing_rule(module, inputs, output):
        module.total_ops += 5
        raise ValueError("custom hook failed")

    inputs = (torch.ones(2, 4, **placement),)
    if fail:
        with pytest.raises(ValueError, match="custom hook failed"):
            profiler(model, inputs, custom_ops={nn.Linear: failing_rule}, verbose=False)
    else:
        assert profiler(model, inputs, verbose=False) == (24, 15)
    assert_restored(model, before)
