"""Opt-in extrapolation for fixed-shape, stateless decoder stacks."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from inspect import signature

import torch
from torch import nn

_SCALARS = (bool, int, float, str, type(None))


def _settings(module):
    for key, value in vars(module).items():
        # layer_idx typically selects a cache slot. Caching must be disabled.
        if key.startswith("_") or key in ("training", "layer_idx"):
            continue
        if isinstance(value, _SCALARS):
            yield key, type(value), value
        elif isinstance(value, tuple) and all(isinstance(v, _SCALARS) for v in value):
            yield key, tuple, tuple((type(v), v) for v in value)


def _structure(block):
    def tensors(named):
        # Device may differ because skipped weights can stay on meta.
        return tuple((name, t.shape, t.dtype) for name, t in named)

    return (
        tuple(
            (name, type(m), m.extra_repr(), tuple(_settings(m)))
            for name, m in block.named_modules()
        ),
        tensors(block.named_parameters()),
        tensors(block.named_buffers()),
    )


def _repetitions(blocks):
    first = {}
    repeats = {}
    for i, block in enumerate(blocks):
        index = first.setdefault(_structure(block), i)
        if i != index:
            repeats[i] = index
    return repeats


def _outer_lists(module, path):
    # Never select an expert bank nested inside a decoder stack.
    if isinstance(module, nn.ModuleList):
        if len(module) > 1:
            yield path, module
        return
    for name, child in module.named_children():
        yield from _outer_lists(child, f"{path}.{name}" if path else name)


def _discover(model):
    # Multimodal models often also have a repeated vision encoder.
    get_decoder = getattr(model, "get_decoder", None)
    decoder = get_decoder() if callable(get_decoder) else None
    if decoder is None:
        decoder = model
    prefix = next((name for name, m in model.named_modules() if m is decoder), None)
    if prefix is None:
        raise ValueError(
            "get_decoder() did not return a registered module. Specify repeat_blocks by path."
        )

    candidates = [
        (path, blocks, repeats)
        for path, blocks in _outer_lists(decoder, prefix)
        if (repeats := _repetitions(blocks))
    ]
    if not candidates:
        raise ValueError("No repeated ModuleList found. Specify repeat_blocks by path or disable it.")
    if len(candidates) == 1:
        return candidates[0]

    config = getattr(decoder, "config", getattr(model, "config", None))
    get_text_config = getattr(config, "get_text_config", None)
    text = get_text_config() if callable(get_text_config) else getattr(config, "text_config", config)
    depth = getattr(text, "num_hidden_layers", None)
    matches = [candidate for candidate in candidates if len(candidate[1]) == depth]
    if len(matches) == 1:
        return matches[0]
    paths = ", ".join(path for path, _, _ in candidates)
    raise ValueError(f"Multiple repeated ModuleLists ({paths}). Specify repeat_blocks by path.")


def _groups(model, path):
    if path is True:
        path, blocks, repeats = _discover(model)
    elif isinstance(path, str):
        blocks = model.get_submodule(path)
        if not isinstance(blocks, nn.ModuleList):
            raise TypeError(f"{path!r} must point to a ModuleList")
        repeats = _repetitions(blocks)
    else:
        raise TypeError("Use True to discover repeated blocks or provide a ModuleList path")

    occurrences = Counter(m for _, m in model.named_modules(remove_duplicate=False))
    for block in blocks:
        for module in block.modules():
            if occurrences[module] > 1:
                raise ValueError("Repeated blocks must not share modules. Tied parameters are OK.")
            if module._forward_hooks or module._forward_pre_hooks or "forward" in vars(module):
                raise ValueError("Repeated blocks must not have hooks or instance forward overrides")
    return path, blocks, repeats


@contextmanager
def representative_blocks(model, path=None):
    """Hide duplicate blocks while allocating an untied model built on meta.

    Discover the stack by default, or provide an explicit ModuleList path.
    Initialize the visible modules inside the context. The skipped blocks are
    restored on exit. Use the same selection in profile(repeat_blocks=...).
    """
    _, blocks, repeats = _groups(model, True if path is None else path)
    # to_empty can silently break aliases, including across the hidden blocks.
    params = [id(p) for _, p in model.named_parameters(remove_duplicate=False)]
    if len(set(params)) != len(params):
        raise ValueError("Selective allocation requires untied parameters")
    with ExitStack() as cleanup:
        for i in repeats:
            cleanup.callback(blocks.__setitem__, i, blocks[i])
            blocks[i] = nn.Identity()
        yield


def _metadata(value):
    if isinstance(value, torch.Tensor):
        return value.shape, value.dtype, value.device
    if isinstance(value, (list, tuple)):
        return type(value), tuple(map(_metadata, value))
    if isinstance(value, dict):
        return {k: _metadata(v) for k, v in value.items()}
    if isinstance(value, _SCALARS):
        return type(value), value
    raise ValueError(f"Unsupported repeated block input {type(value).__name__}. Disable caching.")


def _inputs(args, kwargs):
    hidden = args[0] if args else kwargs.get("hidden_states")
    if not isinstance(hidden, torch.Tensor):
        raise TypeError("Expected a hidden-state tensor as the first argument or hidden_states")
    return hidden, _metadata((args, kwargs))


class _Skip(nn.Module):
    def __init__(self, observed, representative):
        super().__init__()
        self.observed = observed
        self.index = representative
        self.called = False

    def forward(self, *args, **kwargs):
        hidden, inputs = _inputs(args, kwargs)
        if self.called or self.observed.get(self.index) != inputs:
            raise ValueError("Repeated blocks must run once in order with matching inputs")
        self.called = True
        return hidden


@contextmanager
def _skip_repeats(model, path, custom_ops, verbose):
    """Keep list indices intact so each representative gets its own mask."""
    path, blocks, repeats = _groups(model, path)
    if verbose:
        print(f"[INFO] Profiling {len(blocks) - len(repeats)} of {len(blocks)} blocks in {path}.")
    if custom_ops and repeats:
        for name, module in model.named_modules():
            ancestor = not name or path == name or path.startswith(name + ".")
            if ancestor and type(module) in custom_ops:
                raise ValueError("A custom rule above repeated blocks would see a partial model")

    observed = {}

    def record(index):
        def hook(module, args, kwargs):
            if index in observed:
                raise ValueError("Each representative block must run once")
            # Detect positional and default cache arguments before the first
            # block can mutate them. Also check keys accepted via **kwargs.
            bound = signature(module.forward).bind(*args, **kwargs)
            bound.apply_defaults()
            options = {**bound.arguments, **kwargs}
            if options.get("use_cache") or any(
                options.get(key) is not None for key in ("cache", "past_key_value", "past_key_values")
            ):
                raise ValueError("Repeated blocks require use_cache=False and no cache")
            _, observed[index] = _inputs(args, kwargs)

        return hook

    def check_output(module, args, kwargs, output):
        hidden = args[0] if args else kwargs["hidden_states"]
        if not isinstance(output, torch.Tensor) or _metadata(output) != _metadata(hidden):
            raise ValueError("Repeated blocks must return one shape-preserving tensor")

    with ExitStack() as cleanup:
        for index in set(repeats.values()):
            block = blocks[index]
            cleanup.callback(block.register_forward_pre_hook(record(index), with_kwargs=True).remove)
            cleanup.callback(block.register_forward_hook(check_output, with_kwargs=True).remove)
        for i, index in repeats.items():
            cleanup.callback(blocks.__setitem__, i, blocks[i])
            blocks[i] = _Skip(observed, index)
        # named_children() uses strings for ModuleList indices.
        yield blocks, {str(i): str(index) for i, index in repeats.items()}
        if any(not blocks[i].called for i in repeats):
            raise ValueError("Each repeated block must run once")
