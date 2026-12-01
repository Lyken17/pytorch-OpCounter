import torch
import torch.nn as nn

from thop import profile


def test_leaf_module_params():
    cases = [
        (nn.Linear(10, 11), (torch.randn(1, 10),)),
        (nn.Conv2d(3, 8, kernel_size=3), (torch.randn(1, 3, 8, 8),)),
        (nn.LSTM(10, 16), (torch.randn(4, 1, 10),)),
    ]
    for model, inputs in cases:
        expected_params = sum(p.numel() for p in model.parameters())
        _, params = profile(model, inputs=inputs, verbose=False)
        assert params == expected_params


def test_sequential_does_not_double_count_params():
    seq = nn.Sequential(nn.Linear(10, 11), nn.ReLU())
    expected_params = sum(p.numel() for p in seq.parameters())
    _, params = profile(seq, inputs=(torch.randn(1, 10),), verbose=False)
    assert params == expected_params
