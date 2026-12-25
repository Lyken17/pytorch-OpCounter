# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import contextlib
import inspect
from functools import lru_cache
from math import prod
from types import SimpleNamespace

from torch.nn.parameter import UninitializedParameter

from thop.rnn_hooks import (
    count_gru,
    count_gru_cell,
    count_lstm,
    count_lstm_cell,
    count_rnn,
    count_rnn_cell,
    torch,
)
from thop.vision.basic_hooks import (
    count_adap_avgpool,
    count_avgpool,
    count_bilinear,
    count_convNd,
    count_embedding,
    count_linear,
    count_multihead_attention,
    count_normalization,
    count_prelu,
    count_softmax,
    count_upsample,
    logging,
    nn,
    zero_ops,
)

from .utils import prRed
from .vision.calc_func import calculate_parameters

default_dtype = torch.float64

# torch>=2.0
_HOOK_TAKES_KWARGS = "with_kwargs" in inspect.signature(nn.Module.register_forward_hook).parameters
# UninitializedBuffer was added in torch 1.9
_UNINIT = tuple(t for t in (UninitializedParameter, getattr(torch.nn.parameter, "UninitializedBuffer", None)) if t)

register_hooks = {
    # the padding and dropout families through the private base each shares, as the norm families below
    # need for the same reason: naming the two concrete classes left their 10 siblings rule-less, so
    # report_missing warned about layers that have nothing to count and taught the reader to ignore it
    nn.modules.padding._ConstantPadNd: zero_ops,  # padding does not involve any multiplication
    nn.modules.padding._ReflectionPadNd: zero_ops,
    nn.modules.padding._ReplicationPadNd: zero_ops,
    nn.modules.dropout._DropoutNd: zero_ops,
    nn.Conv1d: count_convNd,
    nn.Conv2d: count_convNd,
    nn.Conv3d: count_convNd,
    nn.ConvTranspose1d: count_convNd,
    nn.ConvTranspose2d: count_convNd,
    nn.ConvTranspose3d: count_convNd,
    # the batch- and instance-norm families through the base they share, which count_normalization is
    # already annotated for. A lazy norm needs the base: LazyBatchNorm2d derives from _BatchNorm, not
    # from BatchNorm2d, so its concrete counterpart is a sibling and never appears in its MRO.
    nn.modules.batchnorm._NormBase: count_normalization,
    nn.LayerNorm: count_normalization,
    nn.GroupNorm: count_normalization,
    nn.PReLU: count_prelu,
    # The softmax family shares no base, so each member is registered explicitly.
    nn.Softmax: count_softmax,
    nn.LogSoftmax: count_softmax,
    nn.Softmin: count_softmax,
    nn.Softmax2d: count_softmax,
    nn.ReLU: zero_ops,
    nn.ReLU6: zero_ops,
    nn.LeakyReLU: zero_ops,
    nn.MaxPool1d: zero_ops,
    nn.MaxPool2d: zero_ops,
    nn.MaxPool3d: zero_ops,
    nn.AdaptiveMaxPool1d: zero_ops,
    nn.AdaptiveMaxPool2d: zero_ops,
    nn.AdaptiveMaxPool3d: zero_ops,
    nn.FractionalMaxPool2d: zero_ops,  # a max pool that picks its windows randomly still only selects
    nn.FractionalMaxPool3d: zero_ops,
    nn.modules.pooling._MaxUnpoolNd: zero_ops,  # scattering into a larger zero tensor adds nothing
    nn.AvgPool1d: count_avgpool,
    nn.AvgPool2d: count_avgpool,
    nn.AvgPool3d: count_avgpool,
    nn.AdaptiveAvgPool1d: count_adap_avgpool,
    nn.AdaptiveAvgPool2d: count_adap_avgpool,
    nn.AdaptiveAvgPool3d: count_adap_avgpool,
    nn.Linear: count_linear,
    nn.Bilinear: count_bilinear,
    nn.Upsample: count_upsample,
    nn.UpsamplingBilinear2d: count_upsample,
    nn.UpsamplingNearest2d: count_upsample,
    nn.RNNCell: count_rnn_cell,
    nn.GRUCell: count_gru_cell,
    nn.LSTMCell: count_lstm_cell,
    nn.RNN: count_rnn,
    nn.GRU: count_gru,
    nn.LSTM: count_lstm,
    # containers hold children and compute nothing themselves; they share no base but nn.Module.
    nn.Sequential: zero_ops,
    nn.ModuleList: zero_ops,
    nn.ModuleDict: zero_ops,
    nn.ParameterList: zero_ops,
    nn.ParameterDict: zero_ops,
    # layers that only move elements around: a view, a re-index or a permutation reads and writes each
    # element once and multiplies nothing. The elementwise activations that also reach no rule are left
    # warned about on purpose, because registering one asserts it is free and SiLU, Mish, GELU, GLU and
    # Hardswish each multiply per element, so they want formulas rather than a blanket entry. nn.Fold is
    # out because it sums OVERLAPPING blocks, and an addition per input over a window is the work
    # count_adap_avgpool charges rather than something a view does.
    nn.Identity: zero_ops,
    nn.Flatten: zero_ops,
    nn.Unflatten: zero_ops,
    nn.Unfold: zero_ops,
    nn.PixelShuffle: zero_ops,
    nn.PixelUnshuffle: zero_ops,
    nn.ChannelShuffle: zero_ops,
    # a gather, so it belongs with the block above, but max_norm keeps it out of a blanket zero: that rescale is
    # real work and count_embedding warns rather than assert it away, the way count_upsample does for a mode it has
    # no cost for. nn.EmbeddingBag stays unregistered, since it really does reduce each bag and how many adds that
    # takes is not a function of shape either: padding_idx entries drop out and repeated offsets make empty bags.
    nn.Embedding: count_embedding,
}

if _HOOK_TAKES_KWARGS:
    register_hooks[nn.MultiheadAttention] = count_multihead_attention

if hasattr(nn, "RMSNorm"):  # torch>=2.4, and its elementwise_affine flag is one count_normalization already reads
    register_hooks[nn.RMSNorm] = count_normalization

if hasattr(nn.modules.padding, "_CircularPadNd"):  # torch>=2.1, which is where the CircularPad classes start
    register_hooks[nn.modules.padding._CircularPadNd] = zero_ops

# Built-in leaf types whose forward never invokes any op in functional_hooks, so they need no depth pre-hook.
_NO_FUNC_TYPES = frozenset(register_hooks) - {nn.Linear, nn.MultiheadAttention} | {
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
}
_BUILTIN_HOOKS = frozenset(register_hooks.values())
_SIMPLE_HOOKS = {}


def _count_matmul(args, kwargs, y):
    """Count one multiply-add per output element per element of the contracted axis of a (batched) matrix product."""
    return y.numel() * (args[0] if args else kwargs["input"]).shape[-1]


def _count_addmm(args, kwargs, y):
    """Count the multiply-adds of addmm or baddbmm using the first multiplied matrix."""
    mat1 = args[1] if len(args) > 1 else kwargs.get("mat1", kwargs.get("batch1"))
    return y.numel() * mat1.shape[-1]


def _count_sdpa(args, kwargs, y):
    """Count the query-key and attention-value products of scaled dot-product attention."""
    q, k, v = (*args, *(kwargs[n] for n in ("query", "key", "value")[len(args) :]))[:3]
    return prod(y.shape[:-1]) * k.shape[-2] * (q.shape[-1] + v.shape[-1])


def _count_multi_head_attention(args, kwargs, y):
    """Count functional multi-head attention with the nn.MultiheadAttention rule."""
    _, key, value, embed_dim, num_heads, _, _, bias_k, _, add_zero_attn = args[:10]  # torch passes these positionally
    m = SimpleNamespace(embed_dim=embed_dim, num_heads=num_heads, kdim=key.shape[-1], vdim=value.shape[-1])
    m.bias_k, m.add_zero_attn, m.total_ops = bias_k, add_zero_attn, 0
    count_multihead_attention(m, args, y)
    return m.total_ops


def _count_einsum(args, kwargs, y):
    """Count the multiply-adds of a two-operand einsum; one operand multiplies nothing and more are left uncounted."""
    equation, *operands = args  # torch rewrites the sublist form into an equation before dispatching here
    if len(operands) == 1 and isinstance(operands[0], (list, tuple)):  # einsum(equation, [a, b])
        operands = operands[0]
    if len(operands) != 2:  # more operands contract pairwise along a path this call does not show
        return 0
    lhs, arrow, out = equation.replace(" ", "").partition("->")
    if not arrow:  # implicit output: the ellipsis and every label written once
        out = "..." + "".join(c for c in lhs if lhs.count(c) == 1)
    sizes = []
    for subscripts, t in zip(lhs.split(","), operands):
        head, _, tail = subscripts.partition("...")
        n = t.dim() - len(head) - len(tail)  # ellipsis dims, keyed by position from the right as they broadcast
        sizes.append({k: d for k, d in zip([*head, *range(n, 0, -1), *tail], t.shape) if d != 1})
    # a label one operand lacks or broadcasts from size 1 is summed away there before the product runs, unless kept
    total = 1
    for k in sizes[0].keys() | sizes[1].keys():
        if (k in sizes[0] and k in sizes[1]) or (k in out if isinstance(k, str) else "..." in out):
            total *= sizes[0].get(k, sizes[1].get(k))
    return total


# products a module's forward runs functionally, which no module hook observes
functional_hooks = {
    torch.matmul: _count_matmul,
    torch.Tensor.matmul: _count_matmul,
    torch.Tensor.__matmul__: _count_matmul,
    torch.bmm: _count_matmul,
    torch.Tensor.bmm: _count_matmul,
    torch.mm: _count_matmul,
    torch.Tensor.mm: _count_matmul,
    torch.mv: _count_matmul,
    torch.Tensor.mv: _count_matmul,
    torch.dot: _count_matmul,
    torch.Tensor.dot: _count_matmul,
    torch.addmm: _count_addmm,
    torch.Tensor.addmm: _count_addmm,
    torch.baddbmm: _count_addmm,
    torch.Tensor.baddbmm: _count_addmm,
    torch.einsum: _count_einsum,
    nn.functional.linear: _count_matmul,
    # the projections and attention run inside the call, which the counting mode does not re-enter
    nn.functional.multi_head_attention_forward: _count_multi_head_attention,
}
if hasattr(nn.functional, "scaled_dot_product_attention"):  # torch>=2.0
    functional_hooks[nn.functional.scaled_dot_product_attention] = _count_sdpa

# torch>=1.13: 1.12 ships a TorchFunctionMode that cannot be entered as a context manager
_COUNTS_FUNCTIONS = hasattr(getattr(torch.overrides, "TorchFunctionMode", None), "__enter__")

if _COUNTS_FUNCTIONS:

    class _FunctionCounter(torch.overrides.TorchFunctionMode):
        """Count functional products run outside every module that has a non-zero counting rule of its own."""

        __slots__ = ("depth", "ops")

        def __init__(self):
            """Accumulate into ops while depth, the count of active ruled modules, is zero."""
            super().__init__()
            self.ops = 0
            self.depth = 0

        def __torch_function__(self, func, types, args=(), kwargs=None, _get=functional_hooks.get):
            """Run func and count it when it is a product that no active module rule already accounts for."""
            y = func(*args) if kwargs is None else func(*args, **kwargs)
            rule = _get(func)
            if rule is not None and not self.depth:
                self.ops += rule(args, kwargs or {}, y)
            return y


def _resolve_rule(m_type, custom_ops, verbose, report_missing):
    """Return the counting rule for a module type, or None when no ancestor of it carries one.

    The whole MRO is walked, most derived first, so a subclass of a supported type is counted by that type's rule
    instead of being skipped, and a lazy module resolves through the class it derives from. custom_ops is consulted
    ahead of the built-ins at every level, so a caller's own rule still wins.
    """
    for t in m_type.__mro__:
        if t in custom_ops:  # if defined in both op maps, custom_ops overwrites
            fn = custom_ops[t]
            if verbose:
                print(f"[INFO] Customize rule {getattr(fn, '__qualname__', fn)}() {m_type}.")
            return fn
        if t in register_hooks:
            fn = register_hooks[t]
            if verbose:
                print(f"[INFO] Register {getattr(fn, '__qualname__', fn)}() for {m_type}.")
            return fn
    if report_missing:
        prRed(f"[WARN] Cannot find rule for {m_type}. Treat it as zero Macs.")
    return None


def _register_counter(m, fn, functional=None, return_result=False):
    """Apply a module rule before resuming the count of functional products outside it."""
    cacheable = functional is None and not return_result and fn in _BUILTIN_HOOKS
    counter = _SIMPLE_HOOKS.get(fn) if cacheable else None
    if counter is None:

        def counter(m, args, *output):
            """Only profile_origin passes a hook's return value back to torch."""
            if _HOOK_TAKES_KWARGS and output[0]:
                args = _positional(m, args, output[0])
            result = fn(m, args, output[-1])
            if return_result:
                return result
            if functional is not None:
                functional.depth -= 1

        if cacheable:
            _SIMPLE_HOOKS[fn] = counter

    if _HOOK_TAKES_KWARGS:
        return m.register_forward_hook(counter, with_kwargs=True)
    return m.register_forward_hook(counter)


@lru_cache(maxsize=256)
def _signature(func):
    """Cache parsed forward signatures by function object."""
    return inspect.signature(func)


def _positional(m, args, kwargs):
    """Return supplied arguments in the order m.forward declares them."""
    fwd = m.forward
    func = getattr(fwd, "__func__", None)
    try:
        bound = (
            _signature(func).bind(fwd.__self__, *args, **kwargs)
            if func is not None
            else inspect.signature(fwd).bind(*args, **kwargs)
        )
        bound.apply_defaults()
    except (TypeError, ValueError):
        return ()
    items = iter(bound.arguments.items())
    if func is not None:
        next(items)  # drop bound self
    values = []
    params = bound.signature.parameters
    for name, value in items:
        kind = params[name].kind
        if kind == inspect.Parameter.VAR_POSITIONAL:
            values.extend(value)
        elif kind != inspect.Parameter.VAR_KEYWORD:
            values.append(value)
    return tuple(values)


def _parents_first(roots):
    """List reachable modules with every parent before its children."""
    order, seen = [], set()

    def visit(m):
        seen.add(m)
        for c in m.children():
            if c not in seen:
                visit(c)
        order.append(m)

    for root in roots:
        if root not in seen:
            visit(root)
    order.reverse()
    return order


def _displace_total_ops(m, check_descriptor=True):
    """Temporarily remove a caller-owned `total_ops` buffer or attribute; reject a name thop cannot borrow."""
    kind = None
    if check_descriptor and hasattr(getattr(type(m), "total_ops", None), "__set__"):
        kind = "data descriptor"  # no per-instance value to displace, and the hook's writes never reach the total
    elif "total_ops" in m._parameters:
        kind = "parameter"  # displacing it would come back as a smaller parameter count
    elif "total_ops" in m._modules:
        kind = "child module"  # displacing it would come back as a dropped subtree
    if kind:
        raise TypeError(f"{m!s} owns total_ops as a {kind}; thop needs that name to profile it.")
    displaced = [(store, store["total_ops"]) for store in (m._buffers, m.__dict__) if "total_ops" in store]
    if displaced:
        logging.warning(f"{m!s} already has a .total_ops; it is shadowed while profiling and restored after.")
        for store, _ in displaced:
            del store["total_ops"]
    return displaced


def _restore_modes(prev_training):
    """Restore recorded modes without changing modules attached during forward."""
    if all(m.training == mode for m, mode in prev_training.items()):
        return
    order = _parents_first(prev_training)
    modes = {m: prev_training.get(m, m.training) for m in order}  # read before the first train() call moves any
    for m, was_training in modes.items():
        if m.training != was_training:
            m.train(was_training)
    for m, was_training in modes.items():
        m.training = was_training


def profile_origin(model, inputs, custom_ops=None, verbose=True, report_missing=False):
    """Profile a model with the legacy per-leaf-module traversal, returning total operations and parameters."""
    handler_collection = {}
    displaced_collection = {}
    resolved = {}
    if custom_ops is None:
        custom_ops = {}
    if report_missing:
        verbose = True

    def add_hooks(m):
        m_type = type(m)
        if m_type not in resolved:
            resolved[m_type] = _resolve_rule(m_type, custom_ops, verbose, report_missing)
        fn = resolved[m_type]
        if (any(m.children()) and fn is None) or m in handler_collection:
            return

        displaced = _displace_total_ops(m)
        if displaced:
            displaced_collection[m] = displaced
        # register_buffer discards this flag; restore it without requiring the newer persistent= argument.
        non_persistent = "total_ops" in m._non_persistent_buffers_set
        m.register_buffer("total_ops", torch.zeros(1, dtype=default_dtype))
        if non_persistent:
            m._non_persistent_buffers_set.add("total_ops")
        handler_collection[m] = None
        if fn is not None and fn is not zero_ops:
            handler_collection[m] = _register_counter(m, fn, return_result=True)

    prev_training = {m: m.training for m in model.modules()}

    try:
        if any(prev_training.values()):
            model.eval()
        model.apply(add_hooks)

        with torch.no_grad():
            model(*inputs)

        total_ops = 0
        for m in handler_collection:
            total_ops += m.total_ops

        total_ops = total_ops.item()
        total_params = float(calculate_parameters(model.parameters()))
    finally:  # no failure, at any stage, may leave behind the hooks or the buffers this call created
        torch.clear_autocast_cache()  # torch<2.11 caches no_grad casts that detach the caller's next autocast forward
        for handler in filter(None, handler_collection.values()):
            handler.remove()
        for m in handler_collection:
            m._buffers.pop("total_ops", None)
        for m, displaced in displaced_collection.items():
            for store, value in displaced:
                store["total_ops"] = value
        _restore_modes(prev_training)  # last: it calls train(), which is the caller's code and may raise

    return total_ops, total_params


def profile(
    model: nn.Module,
    inputs,
    custom_ops=None,
    verbose=True,
    ret_layer_info=False,
    report_missing=False,
    stride=None,
    min_cells=1,
):
    """Profiles a PyTorch model, optionally estimating target-image MACs from smaller stride-aligned inputs.

    Proxy inputs are one stride tall and `min_cells` or more strides wide; raise `min_cells` for a model whose cost
    changes form below some input size, e.g. a decoder that selects a fixed number of queries from its anchors.
    """
    handler_collection = {}
    function_handles = []
    fc = _FunctionCounter() if _COUNTS_FUNCTIONS else None
    displaced_collection = {}
    resolved = {}
    if custom_ops is None:
        custom_ops = {}
    if report_missing:
        # overwrite `verbose` option when enable report_missing
        verbose = True

    def enter_rule(*_):
        """Suspend functional counting until the module rule runs."""
        fc.depth += 1

    counted = set()

    def dfs_count(module: nn.Module):
        """Build per-layer (ops, params, children) details bottom-up after forward."""
        total_ops = float(module.__dict__.get("total_ops", 0)) if module in handler_collection else 0.0
        seen_params = {
            id(p): p.nelement()
            for p in module._parameters.values()
            if p is not None and not isinstance(p, UninitializedParameter)
        }
        ret_dict = {}
        for n, m in module.named_children():
            # every child is walked, whether or not it carries a rule of its own: a rule accounts for its
            # module's own arithmetic, not for its subtree's, so the two are added rather than one replacing
            # the other. This is what the root of the traversal has always done with its own total_ops above
            m_ops, m_params, next_dict = dfs_count(m)
            ret_dict[n] = (m_ops, float(sum(m_params.values())), next_dict)
            seen_params.update(m_params)
            if m in counted:  # a module reached through several parents already accumulated all of its calls
                continue
            counted.add(m)
            total_ops += m_ops
        return total_ops, seen_params, ret_dict

    prev_training = {m: m.training for m in model.modules()}  # per module: model.eval() below recurses

    try:
        if any(prev_training.values()):
            model.eval()
            modules = list(model.modules())
        else:
            modules = prev_training

        for m in modules:
            m_type = type(m)
            entry = resolved.get(m_type)
            if entry is None:
                fn = _resolve_rule(m_type, custom_ops, verbose, report_missing)
                is_desc = (
                    fn is not None and fn is not zero_ops and hasattr(getattr(m_type, "total_ops", None), "__set__")
                )
                entry = resolved[m_type] = (fn, is_desc)
            fn, is_desc = entry
            if fn is None or fn is zero_ops or (fn is count_upsample and m.mode in ("nearest", "nearest-exact")):
                continue
            if is_desc:
                raise TypeError(f"{m!s} owns total_ops as a data descriptor; thop needs that name to profile it.")
            displaced = _displace_total_ops(m, check_descriptor=False)
            if displaced:
                displaced_collection[m] = displaced
            needs_depth = fc is not None and not (
                m_type in _NO_FUNC_TYPES
                and fn in _BUILTIN_HOOKS
                and "forward" not in m.__dict__
                and not hasattr(m, "parametrizations")
            )
            handler_collection[m] = _register_counter(m, fn, functional=fc if needs_depth else None)
            if needs_depth:  # a module's rule accounts for its own products, as a custom attention rule does
                function_handles.append(m.register_forward_pre_hook(enter_rule))

        def run(input_values):
            """Profile one set of inputs while reusing the registered hooks."""
            # Start each forward with plain integers, bypassing nn.Module.__setattr__.
            for m in handler_collection:
                m.__dict__["total_ops"] = 0
            if fc is not None:
                fc.ops = 0
                fc.depth = 0
            with torch.no_grad(), fc if fc is not None else contextlib.nullcontext():
                model(*input_values)
            # Count the executed hook record and functional products; build the surviving tree only when requested.
            total = sum(float(m.__dict__.get("total_ops", 0)) for m in handler_collection) + (fc.ops if fc else 0)
            return total, dfs_count(model)[2] if ret_layer_info else {}

        if stride is None or ret_layer_info:
            total_ops, ret_dict = run(inputs)
        else:
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor) or inputs[0].ndim != 4:
                raise ValueError("stride requires inputs to contain one BCHW image tensor")
            stride = (
                (stride, stride)
                if isinstance(stride, int) and not isinstance(stride, bool)
                else tuple(stride)
                if hasattr(stride, "__iter__")
                else ()
            )
            if len(stride) != 2 or any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in stride):
                raise ValueError("stride must be a positive integer or a pair of positive integers")
            if isinstance(min_cells, bool) or not isinstance(min_cells, int) or min_cells < 1:
                raise ValueError("min_cells must be a positive integer")

            image = inputs[0]
            target_height, target_width = image.shape[-2:]
            fixed_ops = (  # size-independent costs, or adaptive pools that make every layer after them one
                nn.Linear,
                nn.Bilinear,
                nn.modules.pooling._AdaptiveAvgPoolNd,
                nn.modules.pooling._AdaptiveMaxPoolNd,
                nn.RNNBase,
                nn.RNNCell,
                nn.GRUCell,
                nn.LSTMCell,
            )
            has_uninit = any(
                isinstance(t, _UNINIT) for m in modules for t in (*m._parameters.values(), *m._buffers.values())
            )
            # Attention is quadratic in image area and a caller's own rule may be anything, so a model carrying either,
            # or running functional products, fits a quadratic through three proxies and checks it against a fourth,
            # measuring directly on a mismatch.
            quadratic = any(
                isinstance(m, nn.MultiheadAttention) or (custom_ops and any(t in custom_ops for t in type(m).__mro__))
                for m in modules
            )
            has_fixed = any(
                isinstance(m, fixed_ops) or (isinstance(m, nn.Upsample) and m.size is not None) for m in modules
            )
            required_samples = 4 if quadratic else 2 if has_fixed else 1
            cells = (target_height // stride[0]) * (target_width // stride[1])  # a proxy is k stride cells wide
            ops = []
            # proxies pay off only while the planned ones, from min_cells cells wide, cover at most a quarter of the target
            planned = required_samples * min_cells + required_samples * (required_samples - 1) // 2
            if not has_uninit and target_height % stride[0] == target_width % stride[1] == 0 and 4 * planned <= cells:
                seen_functional = False
                try:
                    while len(ops) < (4 if seen_functional else required_samples):
                        width = stride[1] * (min_cells + len(ops))
                        ops.append(run((image.new_zeros((*image.shape[:-2], stride[0], width)),))[0])
                        if fc is not None and fc.ops and not seen_functional:
                            seen_functional = True
                            if required_samples < 4 and 4 * (4 * min_cells + 6) > cells:
                                ops.clear()
                                break
                except Exception:
                    ops.clear()

            if ops and (len(ops) < 4 or ops[3] - 3 * ops[2] + 3 * ops[1] - ops[0] == 0):
                # Newton forward differences from k=min_cells; a single spatial-only sample is proportional to k
                if len(ops) == 1:
                    total_ops = ops[0] * cells / min_cells
                else:
                    t = cells - min_cells
                    d1 = ops[1] - ops[0]
                    d2 = ops[2] - 2 * ops[1] + ops[0] if len(ops) > 2 else 0.0
                    total_ops = ops[0] + t * d1 + t * (t - 1) // 2 * d2
                ret_dict = {}
            else:
                total_ops, ret_dict = run(inputs)
        # Parameters belong to the module tree, not to the traced call. parameters() deduplicates shared tensors
        # and includes unsupported or unexecuted modules.
        total_params = float(calculate_parameters(model.parameters()))
    finally:  # no failure, at any stage, may leave behind hooks or temporary attributes
        torch.clear_autocast_cache()  # torch<2.11 caches no_grad casts that detach the caller's next autocast forward
        for handler in (*handler_collection.values(), *function_handles):
            handler.remove()
        for m in handler_collection:
            m.__dict__.pop("total_ops", None)
        for m, displaced in displaced_collection.items():
            for store, value in displaced:
                store["total_ops"] = value
        _restore_modes(prev_training)  # last: it calls train(), which is the caller's code and may raise

    if ret_layer_info:
        return total_ops, total_params, ret_dict
    return total_ops, total_params
