"""Opt-in extrapolation for fixed-shape decoder stacks."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from inspect import signature
from operator import itemgetter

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


def _tensor_meta(tensor):
    return tensor.shape, tensor.dtype, tensor.device


class _BlockInputs:
    """Index a call's tensors and state containers by their paths in (args, kwargs)."""

    def __init__(self, args, kwargs):
        self.values = {}
        self.cache_disabled = kwargs.get("cache", ...) is None
        self.metadata = self._describe((args, kwargs), ())
        self.hidden = (0, 0) if args else (1, "hidden_states")
        if not isinstance(self.values.get(self.hidden), torch.Tensor):
            raise TypeError("Expected a hidden-state tensor as the first argument or hidden_states")

    def _describe(self, value, path):
        if isinstance(value, _SCALARS):
            # With caching off, a cache slot identifies the call site only.
            if (
                self.cache_disabled and type(value) is int and len(path) == 2 and path[0] == 1
                and (path[1] == "cache_idx" or path[1].endswith("_cache_idx"))
            ):
                return int
            return type(value), value
        if len(path) >= 2:
            self.values[path] = value
        if isinstance(value, torch.Tensor):
            return _tensor_meta(value)
        if isinstance(value, Mapping):
            return type(value), {k: self._describe(v, (*path, k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value), tuple(self._describe(v, (*path, i)) for i, v in enumerate(value))
        raise ValueError(f"Unsupported repeated block input {type(value).__name__}")

    def snapshot(self):
        # Even replacing a tensor with a same-shaped one is a write that a
        # skipped block could not reproduce. Inference tensors lack versions.
        versions = {
            path: (id(x), x._version if isinstance(x, torch.Tensor) and not x.is_inference() else None)
            for path, x in self.values.items()
        }
        return self.metadata, versions

    def _state_candidates(self, value):
        for path, tensor in self.values.items():
            if path == self.hidden or not isinstance(tensor, torch.Tensor):
                continue
            # A square attention mask can match a projected key when the
            # sequence length equals the key width. Masks need an exact alias.
            if path[0] == 1 and (path[1] == "mask" or path[1].endswith("_mask")):
                continue
            if _tensor_meta(tensor) == _tensor_meta(value):
                yield path

    def bind_output(self, value, first=True):
        """Reconstruct the output of another call with matching input metadata."""
        if first and isinstance(value, torch.Tensor):
            if _tensor_meta(value) != _tensor_meta(self.values[self.hidden]):
                raise ValueError("Repeated blocks must preserve hidden shape, dtype and device")
            return itemgetter(self.hidden)
        if not first:
            if value is None:
                return lambda current: None
            # Prefer an exact alias, even if other inputs have identical shapes.
            matches = [path for path, x in self.values.items() if x is value]
            if not matches and isinstance(value, torch.Tensor):
                # A projected state can be new storage. Only pass it through
                # when one auxiliary input has the same tensor metadata.
                matches = list(self._state_candidates(value))
            if len(matches) == 1:
                return itemgetter(matches[0])
            if matches:
                raise ValueError("Repeated block output needs a unique matching state input")
            if isinstance(value, torch.Tensor):
                # A newly projected state (e.g. a KV pair for the next pass)
                # can have no input counterpart. Never guess how to reproduce
                # a view into an input, which would lose its alias semantics.
                if any(
                    isinstance(x, torch.Tensor) and x.untyped_storage() is value.untyped_storage()
                    for x in self.values.values()
                ):
                    raise ValueError("Cannot reconstruct a view of a repeated block input")
                if value.is_floating_point():
                    shape, dtype, device = _tensor_meta(value)
                    return lambda current: torch.zeros(shape, dtype=dtype, device=device)
                # Keep discrete indices valid and isolate each consumer.
                template = value.detach().clone()
                return lambda current: template.clone()

        # The first output is the hidden state. Rebuild the outer structure
        # with the skipped call's own inputs wherever state passes through.
        if isinstance(value, (tuple, list)) and value:
            items = [self.bind_output(v, first and i == 0) for i, v in enumerate(value)]
            cls = type(value)
            if hasattr(value, "_fields"):  # named tuple
                return lambda current: cls(*(get(current) for get in items))
            return lambda current: cls(get(current) for get in items)
        if type(value) is dict and value:
            fields = {k: self.bind_output(value[k], first and i == 0) for i, k in enumerate(value)}
            return lambda current: {k: get(current) for k, get in fields.items()}
        raise ValueError(f"Unsupported repeated block output {type(value).__name__}")


class _BlockGroup:
    """Measure one physical block for each distinct call within a visit."""

    def __init__(self, block, read_cost):
        self.block = block
        self.read_cost = read_cost
        self.observed = defaultdict(list)
        self.previous = {}
        self.signature = signature(block.forward)

    def run(self, visit, args, kwargs):
        inputs = _BlockInputs(args, kwargs)
        cases = self.observed[visit]
        hidden = _tensor_meta(inputs.values[inputs.hidden])
        for expected, metadata, recipe, costs in cases:
            if hidden != expected:
                raise ValueError("Repeated blocks must have matching hidden-state metadata")
            if inputs.metadata == metadata:
                return recipe(inputs.values), costs

        # A new visit can use a different mask, state or branch. Measure it
        # on the resident block even when the loop starts at a skipped index.
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        options = {**bound.arguments, **kwargs}
        if options.get("use_cache") or any(
            options.get(key) is not None for key in ("cache", "past_key_value", "past_key_values")
        ):
            raise ValueError("Repeated blocks require use_cache=False and no cache")
        snapshot = inputs.snapshot()
        output = self.block(*args, **kwargs)
        if snapshot != _BlockInputs(args, kwargs).snapshot():
            raise ValueError("Repeated blocks cannot mutate shared inputs")

        # Both backends accumulate direct costs. Only the increase belongs
        # to this call, including any rule on the block itself.
        costs = {}
        for name, module in self.block.named_modules():
            total = self.read_cost(module)
            costs[name] = total - self.previous.get(name, 0)
            self.previous[name] = total
        cases.append((hidden, inputs.metadata, inputs.bind_output(output), costs))
        return output, costs


class _BlockCalls(nn.Module):
    """Keep separate visit counts and submodule totals for each physical layer."""

    def __init__(self, group, first):
        super().__init__()
        self.group = group
        # Register the shared representative exactly once for profiler hooks.
        self.block = group.block if first else None
        self.visits = 0
        self.costs = Counter()

    def forward(self, *args, **kwargs):
        if self.block is None and not self.group.observed:
            raise ValueError("The representative block must run at least once before its copies")
        output, costs = self.group.run(self.visits, args, kwargs)
        self.visits += 1
        self.costs.update(costs)
        return output


@contextmanager
def _skip_repeats(model, path, custom_ops, verbose, read_cost):
    """Keep list indices intact so every call gets its own mask and state."""
    path, blocks, repeats = _groups(model, path)
    if verbose:
        print(f"[INFO] Using {len(blocks) - len(repeats)} of {len(blocks)} blocks in {path} as representatives.")
    if custom_ops and repeats:
        for name, module in model.named_modules():
            ancestor = not name or path == name or path.startswith(name + ".")
            if ancestor and type(module) in custom_ops:
                raise ValueError("A custom rule above repeated blocks would see a partial model")

    groups = {i: _BlockGroup(blocks[i], read_cost) for i in set(repeats.values())}
    calls = {}
    with ExitStack() as cleanup:
        for group in groups.values():
            # Release state templates and the reference back to dispatch hooks.
            cleanup.callback(group.observed.clear)
            cleanup.callback(setattr, group, "read_cost", None)
        for i in groups.keys() | repeats.keys():
            cleanup.callback(blocks.__setitem__, i, blocks[i])
            group = groups[repeats.get(i, i)]
            calls[str(i)] = _BlockCalls(group, i in groups)
            blocks[i] = calls[str(i)]
        yield blocks, calls
        if any(not layer.visits for layer in calls.values()):
            raise ValueError("Each repeated block must run at least once")
