import warnings
from collections.abc import Mapping
from contextlib import ExitStack
from inspect import signature

import torch
from torch import nn

from .functional import FunctionalCounter
from .rnn_hooks import (
    count_gru,
    count_gru_cell,
    count_lstm,
    count_lstm_cell,
    count_rnn,
    count_rnn_cell,
)
from .utils import prRed
from .vision.basic_hooks import (
    count_adap_avgpool,
    count_avgpool,
    count_convNd,
    count_linear,
    count_multihead_attention,
    count_normalization,
    count_prelu,
    count_relu,
    count_rms_norm,
    count_softmax,
    count_upsample,
    is_rms_norm,
    zero_ops,
)

register_hooks = {
    nn.ZeroPad2d: zero_ops,  # padding does not involve any multiplication.
    nn.Conv1d: count_convNd,
    nn.Conv2d: count_convNd,
    nn.Conv3d: count_convNd,
    nn.ConvTranspose1d: count_convNd,
    nn.ConvTranspose2d: count_convNd,
    nn.ConvTranspose3d: count_convNd,
    nn.SyncBatchNorm: count_normalization,
    nn.BatchNorm1d: count_normalization,
    nn.BatchNorm2d: count_normalization,
    nn.BatchNorm3d: count_normalization,
    nn.LayerNorm: count_normalization,
    nn.InstanceNorm1d: count_normalization,
    nn.InstanceNorm2d: count_normalization,
    nn.InstanceNorm3d: count_normalization,
    nn.PReLU: count_prelu,
    nn.Softmax: count_softmax,
    nn.ReLU: zero_ops,
    nn.ReLU6: zero_ops,
    nn.LeakyReLU: count_relu,
    nn.MaxPool1d: zero_ops,
    nn.MaxPool2d: zero_ops,
    nn.MaxPool3d: zero_ops,
    nn.AdaptiveMaxPool1d: zero_ops,
    nn.AdaptiveMaxPool2d: zero_ops,
    nn.AdaptiveMaxPool3d: zero_ops,
    nn.AvgPool1d: count_avgpool,
    nn.AvgPool2d: count_avgpool,
    nn.AvgPool3d: count_avgpool,
    nn.AdaptiveAvgPool1d: count_adap_avgpool,
    nn.AdaptiveAvgPool2d: count_adap_avgpool,
    nn.AdaptiveAvgPool3d: count_adap_avgpool,
    nn.Linear: count_linear,
    nn.MultiheadAttention: count_multihead_attention,
    nn.Embedding: zero_ops,
    nn.Identity: zero_ops,
    nn.Dropout: zero_ops,
    nn.Upsample: count_upsample,
    nn.UpsamplingBilinear2d: count_upsample,
    nn.UpsamplingNearest2d: count_upsample,
    nn.RNNCell: count_rnn_cell,
    nn.GRUCell: count_gru_cell,
    nn.LSTMCell: count_lstm_cell,
    nn.RNN: count_rnn,
    nn.GRU: count_gru,
    nn.LSTM: count_lstm,
    nn.Sequential: zero_ops,
    nn.PixelShuffle: zero_ops,
}


def profile_origin(model, inputs, custom_ops=None, verbose=True, report_missing=False):
    """Return a MAC-based estimate and parameter count using leaf module rules."""
    return _profile(model, inputs, custom_ops, verbose, report_missing, leaves_only=True)


def profile(
    model: nn.Module,
    inputs,
    custom_ops=None,
    verbose=True,
    ret_layer_info=False,
    report_missing=False,
    *,
    count_functional=True,
    kwargs=None,
    backend="ModuleHook",
    repeat_blocks=None,
):
    """Return a MAC-based operation estimate and unique parameter count.

    Dense convolution/linear/matrix products exclude separate bias additions.
    Other operators use the documented per-rule estimates. These estimates
    omit some scalar FLOPs. Pass model keyword arguments via kwargs.

    ModuleHook uses module rules and optional functional counting.
    TorchDispatchMode attributes executed operators to the innermost module.
    A custom module rule owns its whole subtree in either backend.

    Set repeat_blocks=True to discover a fixed-shape stack or pass a ModuleList
    path to select one explicitly. THOP runs one representative per structure
    for each visit and input signature. It sums visits for each physical layer
    and passes through hidden states and matching auxiliary inputs on skips.
    Repeated blocks must not mutate shared state or change cost based on values
    or layer indices. The default runs every block.
    """
    if backend not in ("ModuleHook", "TorchDispatchMode"):
        raise ValueError(f"Unknown backend {backend!r}. Choose 'ModuleHook' or 'TorchDispatchMode'.")
    if backend == "TorchDispatchMode" and not count_functional:
        raise ValueError("count_functional=False is only supported by backend='ModuleHook'")
    return _profile(
        model,
        inputs,
        custom_ops,
        verbose,
        report_missing,
        ret_layer_info=ret_layer_info,
        count_functional=count_functional,
        kwargs=kwargs,
        backend=backend,
        repeat_blocks=repeat_blocks,
    )


def _counter_hook(rule, counts, ignored_params=None):
    def hook(module, inputs, kwargs, output):
        if kwargs:
            inputs = signature(module.forward).bind(*inputs, **kwargs).args
        # Expose the legacy hook API only while the rule runs. Shadow existing
        # attributes (including buffers) without touching the model's state_dict.
        attrs = vars(module)
        names = ("total_ops", "total_params")
        saved = {name: attrs[name] for name in names if name in attrs}
        # Module.__setattr__ routes += through the buffer/parameter registry.
        for key in ("_buffers", "_parameters"):
            if any(name in attrs[key] for name in names):
                saved[key] = attrs[key]
                attrs[key] = {k: v for k, v in attrs[key].items() if k not in names}
        attrs["total_ops"] = counts[module]
        attrs["total_params"] = torch.zeros_like(counts[module])
        try:
            rule(module, inputs, output)
            counts[module] = module.total_ops
            if ignored_params is not None:
                value = module.total_params
                if torch.is_tensor(value):
                    value = value.any()
                if value:
                    ignored_params.add(type(module))
        finally:
            for name in names:
                attrs.pop(name, None)
            attrs.update(saved)

    return hook


def _profile(
    model,
    inputs,
    custom_ops,
    verbose,
    report_missing,
    *,
    ret_layer_info=False,
    leaves_only=False,
    count_functional=False,
    kwargs=None,
    backend="ModuleHook",
    repeat_blocks=None,
):
    custom_ops = custom_ops or {}
    ignored_params = set()
    counts = {}
    reported = set()
    dispatch = backend == "TorchDispatchMode"

    def read_cost(module, path=None):
        if dispatch:
            # Repeated subtrees have a unique path while their hooks are active.
            if path is None:
                path = counter.paths[module][0]
            return counter.macs.get(path, 0)
        ops = counts[module].item() if module in counts else 0
        if counter is not None:
            ops += counter.macs.get(module, 0)
        return ops

    with ExitStack() as cleanup:
        blocks, repeats = None, {}
        if repeat_blocks is not None and repeat_blocks is not False:
            from .repeated import _skip_repeats

            blocks, repeats = cleanup.enter_context(
                _skip_repeats(model, repeat_blocks, custom_ops, verbose, read_cost)
            )

        if dispatch:
            from .dispatch import DispatchCounter

            track_paths = ret_layer_info or bool(repeats)
            counter = DispatchCounter(model if track_paths else None, counts, verbose, report_missing)
        else:
            counter = FunctionalCounter(counts) if count_functional else None
        states = {module: module.training for module in model.modules()}
        for module, training in states.items():
            cleanup.callback(setattr, module, "training", training)
        model.eval()

        for module in states:
            if leaves_only and next(module.children(), None) is not None:
                continue
            cls = type(module)
            rule = custom_ops.get(cls)
            if not dispatch and cls not in custom_ops:
                rule = count_rms_norm if is_rms_norm(module) else register_hooks.get(cls)
                # An override may skip normalization or run it multiple times.
                # Let the functional counter observe those calls individually.
                if (
                    rule is None
                    and isinstance(module, nn.LayerNorm)
                    and cls.forward is nn.LayerNorm.forward
                ):
                    rule = count_normalization
            if cls not in reported and (not dispatch or rule is not None):
                if rule is not None and (verbose or report_missing):
                    action = "Customize" if cls in custom_ops else "Register"
                    name = getattr(rule, "__qualname__", type(rule).__name__)
                    print(f"[INFO] {action} {name}() for {cls}.")
                elif rule is None and report_missing:
                    prRed(f"[WARN] Cannot find MAC rule for {cls}. No module-level estimate.")
                reported.add(cls)
            if rule is not None:
                counts[module] = torch.zeros(1, dtype=torch.float64, device="cpu")
                hook = _counter_hook(rule, counts, ignored_params if cls in custom_ops else None)
                if dispatch:
                    hook = counter.custom_hook(hook)
                handle = module.register_forward_hook(hook, with_kwargs=True)
                cleanup.callback(handle.remove)

            if counter is not None:
                cleanup.callback(
                    module.register_forward_pre_hook(counter.enter, prepend=True).remove
                )
                cleanup.callback(
                    module.register_forward_hook(counter.leave, always_call=True).remove
                )

        if dispatch:
            cleanup.enter_context(counter.rms_norm)
        if counter is not None:
            cleanup.enter_context(counter)
        with torch.no_grad():
            if kwargs is None:
                kwargs = {}
            if isinstance(inputs, Mapping):
                model(**inputs, **kwargs)
            else:
                model(*inputs, **kwargs)

    # Warn at the caller after restoring the model, even when warnings are errors.
    if ignored_params:
        names = ", ".join(sorted(cls.__name__ for cls in ignored_params))
        warnings.warn(
            f"custom_ops for {names} set total_params, which THOP ignores. "
            "Update total_ops only. THOP counts unique parameters from model.parameters().",
            stacklevel=3,
        )

    # Module hooks accumulate by instance. Dispatch tracks the actual call path.
    visited = set()

    def collect(module, path="", costs=None):
        if costs is None and not dispatch:
            if module in visited:
                return 0, {}
            visited.add(module)
        ops = read_cost(module, path) if costs is None else costs[path]
        layers = {}
        if not dispatch and module in counts and (
            type(module) in custom_ops or not isinstance(module, (nn.Sequential, nn.ModuleList))
        ):
            return ops, layers
        for name, child in module.named_children():
            if module is blocks and name in repeats:
                # Reuse the representative's rule ownership with this physical
                # layer's accumulated visit costs. Count restored parameters once.
                layer = repeats[name]
                child_ops, children = collect(layer.group.block, costs=layer.costs)
            else:
                child_ops, children = collect(child, f"{path}.{name}" if path else name, costs)
            # A child can also run directly, outside its parent's override.
            if dispatch and module in counts and not child_ops:
                continue
            ops += child_ops
            if ret_layer_info:
                params = sum(p.numel() for p in child.parameters())
                layers[name] = (child_ops, params, children)
        return ops, layers

    params = sum(p.numel() for p in model.parameters())
    if dispatch and not ret_layer_info and not repeats:
        return sum(counter.macs.values()), params
    ops, layers = collect(model)
    if ret_layer_info:
        return ops, params, layers
    return ops, params
