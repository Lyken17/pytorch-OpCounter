import pytest
import torch
from torch import nn
from torch.nn import functional as F

from thop import profile


def test_backend_selection_and_executed_branch():
    class Branch(nn.Module):
        def forward(self, x):
            if x.sum() > 0:
                return F.conv2d(x, x.new_ones((2, 1, 2, 2)))
            return x

    model = Branch()
    x = torch.ones(1, 1, 3, 3)
    assert profile(model, (x,)) == profile(model, (x,), backend="ModuleHook") == (0, 0)
    assert profile(model, (x,), backend="TorchDispatchMode") == (32, 0)
    assert profile(model, (-x,), backend="TorchDispatchMode") == (0, 0)


def test_invalid_backend_options():
    model = nn.Identity()
    inputs = (torch.ones(1),)
    with pytest.raises(ValueError, match="backend"):
        profile(model, inputs, backend="unknown")
    with pytest.raises(ValueError, match="count_functional"):
        profile(model, inputs, backend="TorchDispatchMode", count_functional=False)


def test_nested_operator_ownership():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 4)

        def forward(self, x):
            y = self.proj(x)
            return y @ y.mT

    result = profile(
        nn.Sequential(Block()), (torch.ones(2, 3),), backend="TorchDispatchMode", ret_layer_info=True
    )
    # The child owns its 24 MACs. The block adds 16 after the child returns.
    assert result == (40, 16, {"0": (40, 16, {"proj": (24, 16, {})})})


def test_custom_rule_only_overrides_calls_in_its_subtree():
    class Block(nn.Sequential):
        pass

    def custom(module, inputs, output):
        module.total_ops += 5

    shared = nn.Linear(3, 3, bias=False)
    model = nn.Sequential(Block(shared), shared)
    result = profile(
        model,
        (torch.ones(2, 3),),
        backend="TorchDispatchMode",
        custom_ops={Block: custom},
        ret_layer_info=True,
    )
    assert result == (23, 9, {"0": (5, 9, {}), "1": (18, 9, {})})


def test_shared_layer_is_charged_to_the_active_branch():
    class Branches(nn.Module):
        def __init__(self):
            super().__init__()
            shared = nn.Linear(3, 3, bias=False)
            self.first = nn.Sequential(shared)
            self.second = nn.Sequential(shared)

        def forward(self, x):
            return self.second(self.second(x))

    model = Branches()
    inputs = (torch.ones(2, 3),)
    macs, params, layers = profile(model, inputs, backend="TorchDispatchMode", ret_layer_info=True)
    assert (macs, params) == profile(model, inputs, backend="TorchDispatchMode") == (36, 9)
    assert layers["first"] == (0, 9, {"0": (0, 9, {})})
    assert layers["second"] == (36, 9, {"0": (36, 9, {})})


def test_custom_rule_suppresses_nested_rules_and_hook_math():
    def custom(module, inputs, output):
        # Neither computation inside the custom hook nor its child should count.
        _ = output @ output.T
        module.total_ops += 7

    def unexpected(*args):
        pytest.fail("A parent rule already covers this child")

    model = nn.Sequential(nn.Linear(3, 2))
    rules = {nn.Sequential: custom, nn.Linear: unexpected}
    assert profile(model, (torch.ones(2, 3),), rules, backend="TorchDispatchMode") == (7, 8)


def test_direct_call_to_child_of_overridden_module():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Sequential(nn.Linear(4, 4))

        def forward(self, x):
            return self.block[0](self.block(x))

    def custom(module, inputs, output):
        module.total_ops += 9

    result = profile(
        Model(),
        (torch.ones(1, 4),),
        custom_ops={nn.Sequential: custom},
        backend="TorchDispatchMode",
        ret_layer_info=True,
    )
    assert result == (25, 20, {"block": (25, 20, {"0": (16, 20, {})})})


def test_matrix_products_count_each_contraction_once():
    class Products(nn.Module):
        def forward(self, x, y):
            return (
                torch.einsum("bik,bkj->bij", x, y),
                torch.addbmm(x.new_zeros(3, 5), x, y),
                torch.baddbmm(x.new_zeros(2, 3, 5), x, y),
                x[0] @ y[0, :, 0],
                x[0, 0] @ y[0, :, 0],
            )

    inputs = (torch.ones(2, 3, 4), torch.ones(2, 4, 5))
    expected = 3 * (2 * 3 * 4 * 5) + 3 * 4 + 4
    assert profile(Products(), inputs, backend="TorchDispatchMode") == (expected, 0)


@pytest.mark.parametrize(
    "model, shape, expected",
    [
        (nn.Conv2d(4, 6, 3, groups=2), (2, 4, 8, 8), 2 * 6 * 6 * 6 * 2 * 9),
        (nn.ConvTranspose2d(4, 6, 3, stride=2, groups=2), (4, 8, 8), 4 * 8 * 8 * 3 * 9),
        (nn.GroupNorm(2, 4), (2, 4, 3), 7 * 24 / 2 + 4),
        (nn.AdaptiveAvgPool2d(1), (2, 4, 3, 3), 8 * (9 + 1)),
        (nn.AdaptiveAvgPool2d(2), (2, 4, 6, 6), 32 * (9 + 1)),
        (nn.Softmax(dim=-1), (2, 4), 2 * (3 * 4 - 1)),
        (nn.LSTM(8, 4), (5, 2, 8), 5 * 2 * 4 * 4 * (8 + 4)),
    ],
)
def test_operator_macs(model, shape, expected):
    assert profile(model, (torch.ones(shape),), backend="TorchDispatchMode")[0] == expected


def test_report_missing_is_per_operator(capsys):
    class Unregistered(nn.Module):
        def forward(self, x):
            return x.sin().sin()

    result = profile(
        Unregistered(), (torch.ones(2),), backend="TorchDispatchMode", report_missing=True
    )
    assert result == (0, 0)
    log = capsys.readouterr().out
    assert log.count("aten.sin") == 1
    assert "Unregistered" not in log


def test_unrelated_mean_square_is_not_rms_norm():
    class MeanSquare(nn.Module):
        def forward(self, x):
            return x.square().mean(-1, keepdim=True)

    assert profile(MeanSquare(), (torch.ones(2, 4),), backend="TorchDispatchMode") == (0, 0)


@pytest.mark.parametrize("kind", ["out", "broadcast", "scalar", "integer", "empty"])
def test_residual_add_rule_scope(kind):
    class Add(nn.Module):
        def forward(self, x):
            if kind == "out":
                return torch.add(x, x, out=torch.empty_like(x))
            if kind == "broadcast":
                return x + x[0]
            if kind == "scalar":
                return x + 1
            return x + x

    x = torch.ones(0 if kind == "empty" else 2, 3,
                   dtype=torch.int64 if kind == "integer" else torch.float32)
    expected = 3 if kind == "out" else 0
    assert profile(Add(), (x,), backend="TorchDispatchMode", verbose=False) == (expected, 0)


def test_residual_add_attribution_and_custom_override():
    class Add(nn.Module):
        def forward(self, x):
            return x + x

    model = nn.Sequential(Add())
    inputs = (torch.ones(3),)
    assert profile(model, inputs, backend="TorchDispatchMode", ret_layer_info=True) == (
        1.5, 0, {"0": (1.5, 0, {})}
    )

    def custom(module, inputs, output):
        module.total_ops += 7

    assert profile(model, inputs, backend="TorchDispatchMode", custom_ops={Add: custom}) == (7, 0)
