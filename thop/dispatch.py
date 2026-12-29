"""Forward MAC rules for operators observed by TorchDispatchMode."""

from collections import defaultdict
from math import prod

import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .functional import RMS_NORM_FUNCTIONS, rms_norm_args
from .utils import prRed
from .vision.basic_hooks import is_rms_norm
from .vision.calc_func import (
    calculate_conv_macs,
    layer_norm_macs,
    normalization_macs,
    rms_norm_macs,
)

MAC_RULES = {}


def _register(*names):
    """Match overload packets, including out variants, on this PyTorch build."""
    def register(rule):
        for name in names:
            packet = getattr(torch.ops.aten, name, None)
            if packet is not None:
                MAC_RULES[packet] = rule
        return rule

    return register


@_register("dot", "mv", "mm", "bmm", "matmul", "linear")
def _product(args, out, module):
    return out.numel() * args[0].size(-1)


@_register("addmv", "addmv_", "addmm", "addmm_", "baddbmm", "baddbmm_")
def _add_product(args, out, module):
    return out.numel() * args[1].size(-1)


@_register("addbmm", "addbmm_")
def _addbmm(args, out, module):
    # addbmm reduces the batch axis, whereas baddbmm retains it.
    return args[1].size(0) * _add_product(args, out, module)


@_register("convolution", "_convolution")
def _convolution(args, out, module):
    # A transposed convolution distributes each input element across a kernel
    # of output channels, reversing the input and output roles in the formula.
    x, weight = args[:2]
    transposed, groups = args[6], args[8]
    if transposed:
        x, out = out, x
    return calculate_conv_macs(x.shape, out.shape, weight.shape, groups)


@_register("native_batch_norm", "cudnn_batch_norm", "miopen_batch_norm")
def _batch_norm(args, out, module):
    # InstanceNorm also reaches this op with batch and channels folded together.
    x, weight, bias, _, _, training = args[:6]
    return normalization_macs(x.numel(), weight, bias, training, x.size(1))


@_register("layer_norm", "native_layer_norm")
def _layer_norm(args, out, module):
    # Inference mode can expose layer_norm with omitted affine arguments.
    return layer_norm_macs(*args[:4])


@_register("native_group_norm")
def _group_norm(args, out, module):
    return normalization_macs(args[0].numel(), args[1], args[2], True, out[1].numel())


@_register("rms_norm", "_fused_rms_norm")
def _rms_norm(args, out, module):
    x, normalized_shape = args[:2]
    weight = args[2] if len(args) > 2 else None
    return rms_norm_macs(x.numel(), weight, prod(x.shape[:-len(normalized_shape)]))


@_register("avg_pool2d", "avg_pool3d", "_prelu_kernel")
def _per_output(args, out, module):
    return out.numel()


@_register("_adaptive_avg_pool2d", "_adaptive_avg_pool3d")
def _adaptive_pool(args, out, module):
    return args[0].numel() + out.numel()


@_register("mean")
def _mean(args, out, module):
    # Decomposed RMSNorm emits a mean of squares instead of a fused op.
    # Charge the whole rule once here, with one output per reduction group.
    if is_rms_norm(module):
        return rms_norm_macs(args[0].numel(), module.weight, out.numel())
    # PyTorch also lowers global average pooling to mean.
    if isinstance(module, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)):
        return _adaptive_pool(args, out, module)
    return 0


@_register("_softmax")
def _softmax(args, out, module):
    # Dense attention estimates exclude their internal softmax.
    if isinstance(module, nn.Softmax) and out.numel():
        width = out.size(args[1]) if out.ndim else 1
        return (3 * width - 1) * (out.numel() // width)
    return 0


@_register(
    "_scaled_dot_product_flash_attention_for_cpu",
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
)
def _attention(args, out, module):
    # Q @ K.T and probabilities @ V. The output reflects the query head
    # count for grouped-query attention and the value width for cross-attention.
    query, key = args[:2]
    return (query.numel() + out[0].numel()) * key.size(-2)


@_register("_native_multi_head_attention")
def _multi_head_attention(args, out, module):
    query, key, value, embed_dim = args[:4]
    projections = (query.numel() + key.numel() + value.numel() + out[0].numel()) * embed_dim
    if query.is_nested:
        products = sum(q.numel() * k.size(0) for q, k in zip(query.unbind(), key.unbind()))
    else:
        products = query.numel() * key.size(1)
    return projections + 2 * products


@_register("mkldnn_rnn_layer")
def _rnn_layer(args, out, module):
    x, weight_ih, weight_hh = args[:3]
    return x.size(0) * x.size(1) * (weight_ih.numel() + weight_hh.numel())


class _RMSNormContext(TorchFunctionMode):
    """Keep the functional call visible while PyTorch decomposes it."""

    call = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in RMS_NORM_FUNCTIONS:
            return func(*args, **kwargs)
        self.call = args, kwargs
        try:
            return func(*args, **kwargs)
        finally:
            self.call = None


class DispatchCounter(TorchDispatchMode):
    """Charge each operator once to the innermost active module."""

    def __init__(self, model, overrides, verbose, report_missing):
        super().__init__()
        self.overrides = overrides
        self.verbose = verbose
        self.report_missing = report_missing
        self.reported = set()
        self.rms_norm = _RMSNormContext()
        self.resume_depth = None
        self.stack = []
        self.override_depth = 0
        self.macs = defaultdict(int)
        self.paths = defaultdict(list)
        if model is not None:
            for name, module in model.named_modules(remove_duplicate=False):
                self.paths[module].append(name)

    def enter(self, module, inputs):
        paths = self.paths.get(module, (module,))
        path = paths[0]
        if len(paths) > 1 and self.stack:
            # A ModuleList or other container may not run its own forward.
            # Match the nearest active ancestor of a shared layer.
            parent = self.stack[-1][1]
            prefix = parent + "." if parent else ""
            candidates = (p for p in paths if p.startswith(prefix))
            path = min(candidates, key=lambda p: p.count("."), default=path)
        self.stack.append((module, path))
        # The native attention fast path requires no active TorchFunctionMode
        # and is the only implementation that accepts nested tensors.
        if (
            type(module).forward is nn.MultiheadAttention.forward
            and torch.overrides._get_current_function_mode() is self.rms_norm
        ):
            self.rms_norm.__exit__(None, None, None)
            self.resume_depth = len(self.stack)
        if module in self.overrides:
            self.override_depth += 1

    def leave(self, module, inputs, output):
        if self.resume_depth == len(self.stack):
            self.rms_norm.__enter__()
            self.resume_depth = None
        self.stack.pop()
        if module in self.overrides:
            self.override_depth -= 1

    def custom_hook(self, hook):
        def apply(module, inputs, kwargs, output):
            # Only the outermost override runs, including for shared children
            # that can also be called outside the overridden subtree.
            if self.override_depth == 1:
                before = self.overrides[module].item()
                hook(module, inputs, kwargs, output)
                self.macs[self.stack[-1][1]] += self.overrides[module].item() - before

        return apply

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not self.stack or self.override_depth:
            return out

        packet = getattr(func, "overloadpacket", func)
        # CPU can decompose functional RMSNorm under no_grad. Use its single
        # reduction to run the same rule as a native call, even outside a norm module.
        if self.rms_norm.call is not None and packet is torch.ops.aten.mean:
            packet = torch.ops.aten.rms_norm
            args = rms_norm_args(*self.rms_norm.call)
        rule = MAC_RULES.get(packet)
        if (self.verbose or self.report_missing) and packet not in self.reported:
            if rule is not None:
                print(f"[INFO] Register {rule.__name__}() for {packet}.")
            elif self.report_missing:
                prRed(f"[WARN] Cannot find MAC rule for {packet}.")
            self.reported.add(packet)
        if rule is not None:
            owner, path = self.stack[-1]
            self.macs[path] += rule(args, out, owner)
        return out
