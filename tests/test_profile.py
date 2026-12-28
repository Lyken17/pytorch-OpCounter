import warnings
from functools import partial

import pytest
import torch
from torch import nn

from thop import profile


dispatch_profile = pytest.param(partial(profile, backend="TorchDispatchMode"), id="dispatch")


def test_root_linear(profiler):
    assert profiler(nn.Linear(4, 3), (torch.ones(2, 4),)) == (24, 15)


def test_custom_params_warn_once_for_reused_layer(profiler):
    layer = nn.Linear(4, 4, bias=False)
    layer.total_params = 42
    model = nn.Sequential(layer, layer)

    def custom(module, inputs, output):
        module.total_ops += 7
        module.total_params += 70000

    with pytest.warns(UserWarning, match="Linear.*total_params") as caught:
        result = profiler(model, (torch.ones(1, 4),), custom_ops={nn.Linear: custom})
    assert len(caught) == 1
    assert result == (14, 16)
    assert layer.total_params == 42


@pytest.mark.parametrize("profiler", [profile, dispatch_profile])
def test_custom_params_on_composite_module(profiler):
    class Block(nn.Sequential):
        pass

    def custom(module, inputs, output):
        module.total_ops += 12315
        module.total_params = 70000

    model = nn.Sequential(Block(nn.Conv2d(3, 3, 3)))
    with pytest.warns(UserWarning, match="Block.*total_params"):
        result = profiler(
            model, (torch.ones(1, 3, 3, 3),), custom_ops={Block: custom}, ret_layer_info=True
        )
    assert result == (12315, 84, {"0": (12315, 84, {})})


def test_custom_ops_only_is_quiet(profiler):
    def custom(module, inputs, output):
        module.total_ops += 7

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = profiler(nn.Linear(4, 3), (torch.ones(1, 4),), custom_ops={nn.Linear: custom})
    assert result == (7, 15)


def test_shared_and_unused_parameters(profiler):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(1))
            self.first = nn.Linear(4, 4, bias=False)
            self.second = nn.Linear(4, 4, bias=False)
            self.second.weight = self.first.weight
            self.unused = nn.Linear(4, 2).requires_grad_(False)

        def forward(self, x):
            return self.scale * self.second(self.first(x))

    assert profiler(Model(), (torch.ones(2, 4),)) == (64, 27)


@pytest.mark.parametrize("fail", [True, False])
def test_state_restored(profiler, fail):
    model = nn.Sequential(nn.Linear(4, 3), nn.Identity(), nn.Dropout())
    model[2].eval()
    model[0].register_forward_hook(lambda *args: None)
    states = [
        (m.training, dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in model.modules()
    ]
    keys = list(model.state_dict())

    if fail:
        with pytest.raises(RuntimeError):
            profiler(model, (torch.ones(2, 5),))
    else:
        assert profiler(model, (torch.ones(2, 4),)) == (24, 15)

    assert states == [
        (m.training, dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in model.modules()
    ]
    assert list(model.state_dict()) == keys
    assert all(
        not hasattr(m, "total_ops") and not hasattr(m, "total_params") for m in model.modules()
    )


def test_existing_attributes_and_failing_custom_hook(profiler):
    model = nn.Linear(4, 3)
    original = torch.tensor([7.0])
    model.register_buffer("total_ops", original)
    model.total_params = 42

    def fail(module, inputs, output):
        module.total_ops += 5
        raise ValueError("custom rule")

    with pytest.raises(ValueError, match="custom rule"):
        profiler(model, (torch.ones(1, 4),), custom_ops={nn.Linear: fail})
    assert model.total_ops is original and original.item() == 7
    assert model.total_params == 42
    assert not model._forward_hooks and model.training


def test_shared_module_across_branches(profiler):
    layer = nn.Linear(4, 4)
    model = nn.Sequential(nn.Sequential(layer), nn.Sequential(layer))
    for _ in range(2):
        assert profiler(model, (torch.ones(1, 4),)) == (32, 20)
        assert not layer._forward_hooks


def test_functional_products_and_override():
    class Products(nn.Module):
        def forward(self, x):
            return x @ x.mT + torch.bmm(x, x.mT)

    def override(module, inputs, output):
        module.total_ops += 7

    model = nn.Sequential(Products())
    inputs = (torch.ones(2, 3, 4),)
    assert profile(model, inputs, ret_layer_info=True) == (144, 0, {"0": (144, 0, {})})
    assert profile(model, inputs, count_functional=False) == (0, 0)
    assert profile(model, inputs, custom_ops={Products: override}) == (7, 0)


@pytest.mark.parametrize("profiler", [profile, dispatch_profile])
def test_keyword_cross_attention(profiler):
    model = nn.MultiheadAttention(8, 2, kdim=4, vdim=6, batch_first=True)
    inputs = {
        "query": torch.randn(2, 3, 8),
        "key": torch.randn(2, 5, 4),
        "value": torch.randn(2, 5, 6),
        "need_weights": False,
    }
    projections = 2 * (2 * 3 * 8 + 5 * (4 + 6)) * 8
    assert profiler(model, inputs)[0] == projections + 2 * 2 * 3 * 5 * 8


def test_keyword_linear():
    assert profile(nn.Linear(4, 3), {"input": torch.randn(2, 4)}) == (24, 15)


@pytest.mark.parametrize("profiler", [profile, dispatch_profile])
def test_mixed_cross_attention_inputs(profiler):
    model = nn.MultiheadAttention(8, 2, batch_first=True)
    query = torch.randn(2, 3, 8)
    context = torch.randn(2, 5, 8)
    expected = profiler(model, (query, context, context))
    kwargs = {"key": context, "value": context, "need_weights": False}
    assert profiler(model, (query,), kwargs=kwargs) == expected


@pytest.mark.parametrize("profiler", [profile, dispatch_profile])
def test_forward_kwargs_with_mapping_and_positional_custom_ops(profiler):
    class Product(nn.Module):
        def forward(self, x, *, weight):
            return x @ weight

    def override(module, inputs, output):
        module.total_ops += 7

    model = Product()
    inputs = {"x": torch.ones(2, 4)}
    kwargs = {"weight": torch.ones(4, 3)}
    assert profiler(model, inputs, kwargs=kwargs) == (24, 0)
    assert profiler(model, (inputs["x"],), {Product: override}, kwargs=kwargs) == (7, 0)
    assert set(inputs) == {"x"} and set(kwargs) == {"weight"}
    with pytest.raises(TypeError, match="multiple values"):
        profiler(model, inputs, kwargs={**inputs, **kwargs})
    assert model.training and not model._forward_hooks and not model._forward_pre_hooks
