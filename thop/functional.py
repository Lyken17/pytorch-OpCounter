"""Functional MAC-based estimates outside registered module rules."""

from collections import defaultdict
from math import prod

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .vision.calc_func import layer_norm_macs, rms_norm_macs

_LAYER_NORM = (F.layer_norm, torch.layer_norm, torch.native_layer_norm)
_ATEN_RMS_NORM = getattr(torch.ops.aten, "rms_norm", None)
RMS_NORM_FUNCTIONS = {
    getattr(F, "rms_norm", None),
    getattr(torch, "rms_norm", None),
    _ATEN_RMS_NORM,
    getattr(_ATEN_RMS_NORM, "default", None),
}

_MATMUL = {
    torch.matmul,
    torch.mm,
    torch.bmm,
    torch.Tensor.matmul,
    torch.Tensor.__matmul__,
    torch.Tensor.mm,
    torch.Tensor.bmm,
}


def rms_norm_args(args, kwargs):
    """Normalize the Python and ATen call signatures for counting."""
    x = args[0] if args else kwargs["input"]
    shape = args[1] if len(args) > 1 else kwargs["normalized_shape"]
    weight = args[2] if len(args) > 2 else kwargs.get("weight")
    return x, shape, weight


class FunctionalCounter(TorchFunctionMode):
    def __init__(self, rules):
        super().__init__()
        self.rules = rules
        self.stack = []
        self.macs = defaultdict(int)

    def enter(self, module, inputs):
        self.stack.append(module)

    def leave(self, module, inputs, output):
        self.stack.pop()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if not self.stack or self.stack[-1] in self.rules:
            return result

        def arg(index, name):
            return args[index] if index < len(args) else kwargs[name]

        if func in _MATMUL or func is F.linear:
            macs = result.numel() * arg(0, "input").size(-1)
        elif func in (torch.addmm, torch.Tensor.addmm):
            # GPT-2 Conv1D uses addmm with a transposed weight layout.
            macs = result.numel() * arg(1, "mat1").size(-1)
        elif func is F.scaled_dot_product_attention:
            query, key = arg(0, "query"), arg(1, "key")
            # Q @ K.T and probabilities @ V, including grouped query heads.
            macs = (query.numel() + result.numel()) * key.size(-2)
        elif func in _LAYER_NORM:
            x, shape = arg(0, "input"), arg(1, "normalized_shape")
            weight = args[2] if len(args) > 2 else kwargs.get("weight")
            bias = args[3] if len(args) > 3 else kwargs.get("bias")
            macs = layer_norm_macs(x, shape, weight, bias)
        elif func in RMS_NORM_FUNCTIONS:
            x, shape, weight = rms_norm_args(args, kwargs)
            macs = rms_norm_macs(x.numel(), weight, prod(x.shape[:-len(shape)]))
        else:
            return result
        self.macs[self.stack[-1]] += macs
        return result
