from types import SimpleNamespace

import pytest
import torch
from torch import nn

from thop import profile
from thop.repeated import representative_blocks


class Block(nn.Module):
    def __init__(self, layer_idx, calls):
        super().__init__()
        self.layer_idx = layer_idx
        self.calls = calls
        self.full_attention = layer_idx % 4 == 3
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states, position_embeddings, use_cache=False, return_tuple=False):
        self.calls.append(self.layer_idx)
        x = self.proj(hidden_states)
        if self.full_attention:
            x = (x @ x.mT) @ x
        return (x,) if return_tuple else x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(Block(i, self.calls) for i in range(8))
        self.head = nn.Linear(4, 4, bias=False)
        self.head.weight = self.model.layers[1].proj.weight

    def forward(self, x, *, keyword=False, truncate=False, fail=False, **kwargs):
        positions = (x, x)
        for i, layer in enumerate(self.model.layers):
            if keyword:
                x = layer(hidden_states=x, position_embeddings=positions, **kwargs)
            else:
                x = layer(x, position_embeddings=positions, **kwargs)
            if kwargs.get("return_tuple"):
                (x,) = x
            if truncate and i == 0:
                x = x[:, :-1]
            if fail and i == 1:
                raise RuntimeError("interrupted forward")
        return self.head(x)


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("details", [False, True])
def test_hybrid_stack(backend, details):
    model = Decoder()
    inputs = {"x": torch.ones(2, 3, 4), "keyword": details, "use_cache": False, "return_tuple": details}
    options = {"backend": backend, "verbose": False, "ret_layer_info": details}
    full = profile(model, inputs, **options)
    assert model.calls == list(range(8))
    # Nine projections (head tied to a skipped block) and two attention pairs.
    assert full[:2] == (9 * 96 + 2 * 144, 8 * 16)

    model.calls.clear()
    fast = profile(model, inputs, repeat_blocks="model.layers", **options)
    assert model.calls == [0, 3]
    assert fast == full


def test_auto_prefers_decoder_and_ignores_nested_lists(capsys):
    class Multimodal(Decoder):
        def get_decoder(self):
            return self.model

    model = Multimodal()
    model.vision = nn.ModuleList(nn.Linear(4, 4) for _ in range(8))
    for block in model.model.layers:
        block.experts = nn.ModuleList(nn.Linear(4, 4) for _ in range(8))
    inputs = (torch.ones(2, 3, 4),)
    full = profile(model, inputs, repeat_blocks=False, ret_layer_info=True)
    assert model.calls == list(range(8))
    model.calls.clear()
    assert profile(model, inputs, repeat_blocks=True, ret_layer_info=True) == full
    assert model.calls == [0, 3]
    assert "2 of 8 blocks in model.layers" in capsys.readouterr().out


def test_auto_requires_an_unambiguous_stack():
    model = Decoder()
    model.other = nn.ModuleList(nn.Linear(4, 4) for _ in range(12))
    inputs = (torch.ones(2, 3, 4),)
    with pytest.raises(ValueError, match=r"model\.layers.*other"):
        profile(model, inputs, repeat_blocks=True)
    assert not model.calls
    manual = profile(model, inputs, repeat_blocks="model.layers")
    model.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=8))
    assert profile(model, inputs, repeat_blocks=True) == manual
    # Some wrappers expose text configuration without a separate decoder.
    model.get_decoder = lambda: None
    model.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(num_hidden_layers=8))
    assert profile(model, inputs, repeat_blocks=True) == manual


def test_auto_requires_a_repeated_structure():
    model = nn.Module()
    model.stack = nn.ModuleList([nn.Linear(4, 8), nn.Linear(8, 4)])
    with pytest.raises(ValueError, match="No repeated ModuleList"), representative_blocks(model):
        pytest.fail("No repeated blocks to allocate")


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_selective_allocation(backend):
    inputs = (torch.ones(2, 3, 4),)
    options = {"backend": backend, "verbose": False, "ret_layer_info": True}
    baseline = Decoder()
    baseline.head = nn.Linear(4, 4, bias=False)
    full = profile(baseline, inputs, **options)

    with torch.device("meta"):
        model = Decoder()
        model.head = nn.Linear(4, 4, bias=False)
    with representative_blocks(model):
        model.to_empty(device="cpu")
        for p in model.parameters():
            nn.init.ones_(p)
    for i, block in enumerate(model.model.layers):
        assert block.proj.weight.is_meta == (i not in (0, 3))

    assert profile(model, inputs, repeat_blocks=True, **options) == full
    assert model.calls == [0, 3]


def test_reject_unsafe_substitutions():
    model = Decoder()
    inputs = (torch.ones(2, 3, 4),)
    with pytest.raises(ValueError, match="untied"), representative_blocks(model, "model.layers"):
        pytest.fail("to_empty would break weight sharing")
    with pytest.raises(ValueError, match="custom rule"):
        profile(model, inputs, repeat_blocks="model.layers", custom_ops={Decoder: lambda *args: None})
    with pytest.raises(TypeError, match="ModuleList"):
        profile(model, inputs, repeat_blocks="head")
    model.model.layers[1] = model.model.layers[0]
    with pytest.raises(ValueError, match="share modules"):
        profile(model, inputs, repeat_blocks="model.layers")


@pytest.mark.parametrize("indices", [(0, 1), (0, 1, 1), (1, 0, 2)])
def test_incomplete_or_reused_stack(indices):
    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))

        def forward(self, x):
            for i in indices:
                x = self.layers[i](x)
            return x

    model = Stack()
    with pytest.raises(ValueError, match="once"):
        profile(model, (torch.ones(2, 4),), repeat_blocks="layers")
    assert all(isinstance(m, nn.Linear) for m in model.layers)


def test_distinguish_parameter_and_buffer_metadata():
    model = Decoder()
    for i, layer in enumerate(model.model.layers):
        layer.register_parameter("scale", nn.Parameter(torch.ones(2 if i == 1 else 1)))
        layer.register_buffer("mask", torch.ones(1, dtype=torch.bool if i == 2 else torch.float))
        layer.window = (2, 2) if i == 5 else (1, 1)
    profile(model, (torch.ones(2, 3, 4),), repeat_blocks="model.layers")
    assert model.calls == [0, 1, 2, 3, 5]


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"fail": True}, RuntimeError),
        ({"truncate": True}, ValueError),
        ({"use_cache": True}, ValueError),
    ],
)
def test_stack_restored_on_error(kwargs, error):
    model = Decoder()
    model.model.layers[1].eval()
    modules = [(m, m.training) for m in model.modules()]
    inputs = (torch.ones(2, 3, 4),)
    with pytest.raises(error):
        profile(model, inputs, repeat_blocks="model.layers", kwargs=kwargs)

    assert [(m, m.training) for m in model.modules()] == modules
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m, _ in modules)
    model.calls.clear()
    profile(model, inputs)
    assert model.calls == list(range(8))


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_qwen_hybrid_decoder(backend):
    qwen = pytest.importorskip("transformers.models.qwen3_5")
    config = qwen.Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        use_cache=False,
    )
    model = qwen.Qwen3_5TextModel(config)
    inputs = {"input_ids": torch.ones(1, 8, dtype=torch.long)}
    options = {"backend": backend, "verbose": False, "ret_layer_info": True}
    full = profile(model, inputs, **options)
    for i, layer in enumerate(model.layers):
        if i not in (0, 3):
            layer.to("meta")
    assert profile(model, inputs, repeat_blocks=True, **options) == full


@pytest.mark.parametrize("cycles", [2, 3, 4])
def test_glm_loop_cpu(cycles):
    glm = pytest.importorskip("transformers.models.glm_loop.modeling_glm_loop")
    config = glm.GlmLoopTextConfig(
        vocab_size=256, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        num_hidden_layers=14, num_attention_heads=4, num_key_value_heads=4,
        n_routed_experts=4, num_experts_per_tok=2, kv_lora_rank=12, q_lora_rank=16,
        qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=8,
        index_n_heads=2, index_head_dim=16, index_topk=4,
        loop_prelude_layers=4, loop_layers=8, loop_coda_layers=2, loop_cycles=cycles,
        loop_swa_window=4, pad_token_id=0, eos_token_id=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]},
    )
    model = glm.GlmLoopForCausalLM._from_config(
        config, attn_implementation="eager", experts_implementation="eager"
    ).eval()
    # Match the sequence length to the KV rank to exercise same-shaped masks and keys.
    ids = torch.arange(12).unsqueeze(0)
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
    options = {"verbose": False, "ret_layer_info": True}
    reference = None
    for mode in (torch.no_grad, torch.inference_mode):
        with mode():
            for backend in ("ModuleHook", "TorchDispatchMode"):
                full = profile(model, inputs, backend=backend, **options)
                if reference is None:
                    reference = full
                assert full == reference
                assert profile(model, inputs, backend=backend, repeat_blocks=True, **options) == full
    # The text model itself normalizes each cycle input before calling its gate.
    total, _, children = reference[2]["model"]
    gate_norms = total - sum(child[0] for child in children.values())
    assert gate_norms == cycles * ids.numel() * (3 * config.hidden_size / 2 + 1)


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("architecture", ["llama", "gpt2", "bert"])
def test_auto_transformer_stack(architecture, backend):
    hf = pytest.importorskip("transformers")
    config = {"vocab_size": 32, "use_cache": False}
    if architecture == "gpt2":
        model = hf.GPT2LMHeadModel(hf.GPT2Config(
            **config, n_embd=16, n_layer=3, n_head=2, n_inner=32, bos_token_id=1, eos_token_id=2,
        ))
    else:
        config.update(hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=2)
        if architecture == "llama":
            model = hf.LlamaForCausalLM(hf.LlamaConfig(**config, num_key_value_heads=1))
        else:
            model = hf.BertModel(hf.BertConfig(**config))

    inputs = {"input_ids": torch.ones(1, 8, dtype=torch.long)}
    options = {"backend": backend, "verbose": False, "ret_layer_info": True}
    full = profile(model, inputs, **options)
    # Executing any duplicate would mix CPU inputs with meta weights.
    (stack,) = (m for m in model.modules() if isinstance(m, nn.ModuleList) and len(m) == 3)
    for block in stack[1:]:
        block.to("meta")
    assert profile(model, inputs, repeat_blocks=True, **options) == full


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("nested", [False, True])
def test_multiple_outputs_pass_current_state_between_layers(backend, nested):
    from collections import UserDict, namedtuple

    Result = namedtuple("Result", ["hidden", "state"])
    calls = []

    class Layer(nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx = layer_idx
            self.phase = "early" if layer_idx < 3 else "late"
            self.write = layer_idx == 3
            self.proj = nn.Linear(4, 4)
            self.mix = nn.Linear(2, 2)

        def forward(self, x, mix, *, shared, selection):
            calls.append(self.layer_idx)
            if self.write:
                shared["late"] = (x[:, :3],)
            if self.phase == "late":
                x = x + shared["late"][0].sum(-1, keepdim=True)
            # Only identity distinguishes the two entries in selection.
            route = selection["choices"][1]
            if nested:
                return Result(self.proj(x), {"mix": self.mix(mix), "aux": [route, None]})
            return self.proj(x), self.mix(mix), route, None

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.stages = nn.ModuleList(Layer(i) for i in range(7))

        def forward(self, x):
            shared = UserDict()
            mix = x[:, :2]
            for i, layer in enumerate(self.stages):
                hidden, previous = x, mix + 1
                selected = torch.full((2, 1), i)
                choices = (selected + 1, selected)
                result = layer(hidden, previous, shared=shared, selection={"choices": choices})
                if nested:
                    x, mix = result.hidden, result.state["mix"]
                    assert isinstance(result.state["aux"], list)
                    route, unused = result.state["aux"]
                else:
                    x, mix, route, unused = result
                assert route is selected and unused is None
                if i not in calls:
                    assert x is hidden and mix is previous
            return x, mix

    model = Stack()
    inputs = (torch.ones(2, 4),)
    options = {"backend": backend, "verbose": False, "ret_layer_info": True}
    full = profile(model, inputs, **options)
    assert calls == list(range(7))
    calls.clear()
    assert profile(model, inputs, repeat_blocks=True, **options) == full
    assert calls == [0, 3, 4]


@pytest.mark.parametrize("problem", ["ambiguous", "unmatched", "mutation", "in_place", "hidden_shape"])
def test_unsafe_state_outputs_restore_model(problem):
    class Layer(nn.Module):
        def forward(self, x, first, second, shared):
            if problem == "mutation":
                # Even replacing a value with an identically shaped one is a write.
                shared["value"] = shared["value"].clone()
                return x, first
            if problem == "ambiguous":
                return x, first + second
            if problem == "in_place":
                shared["value"].add_(1)
                return x, first
            if problem == "hidden_shape":
                return x[:, :1], first
            return x, x[:, :1]

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.stages = nn.ModuleList([Layer(), Layer()])

        def forward(self, x):
            shared = {"value": x[:, :3]}
            for layer in self.stages:
                x, _ = layer(x, x[:, :2], x[:, 2:], shared)
            return x

    model = Stack()
    model.stages[1].eval()
    modules = [(m, m.training) for m in model.modules()]
    with pytest.raises(ValueError):
        profile(model, (torch.ones(2, 4),), repeat_blocks=True)
    assert [(m, m.training) for m in model.modules()] == modules
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m, _ in modules)


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
@pytest.mark.parametrize("details", [False, True])
def test_partial_loop_measures_each_visit_and_signature(backend, details):
    calls = []

    class Layer(nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx = layer_idx
            self.proj = nn.Linear(4, 4, bias=False)
            self.keys = nn.Linear(4, 2, bias=False)

        def forward(self, x, *, cache, loop_cache_idx, attention_mask, local_mask, previous, extra):
            calls.append((self.layer_idx, previous is not None, extra))
            if previous is not None:
                keys, indices = previous
                assert keys is not attention_mask and keys is not local_mask
                x = x + (keys @ keys.mT) @ x.index_select(0, indices)
            if extra:
                x = self.proj(x)
            return self.proj(x), (self.keys(x), torch.arange(len(x)))

    class Loop(nn.Module):
        def __init__(self):
            super().__init__()
            self.stages = nn.ModuleList(Layer(i) for i in range(6))

        def forward(self, x):
            state = {}
            # Both masks happen to have the same shape as the projected keys.
            masks = {"attention_mask": x.new_zeros(2, 2), "local_mask": x.new_ones(2, 2)}
            # Only the middle three layers run three times. The representative
            # itself runs once in the original model, before the loop starts.
            order = [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5]
            for step, i in enumerate(order):
                x, state[i] = self.stages[i](
                    x, cache=None, loop_cache_idx=step, previous=state.get(i), extra=i == 1, **masks
                )
            return x

    model = Loop()
    inputs = (torch.ones(2, 4),)
    opts = {"backend": backend, "ret_layer_info": details, "verbose": False}
    full = profile(model, inputs, **opts)
    # 12 calls to the two projections, one extra projection, six attention pairs.
    assert full[:2] == (12 * 48 + 32 + 6 * 24, 6 * 24)
    assert len(calls) == 12
    calls.clear()
    for layer in model.stages[1:]:
        layer.to("meta")
    assert profile(model, inputs, repeat_blocks=True, **opts) == full
    assert calls == [(0, False, False), (0, False, True), (0, True, False), (0, True, False)]
    if details:
        layers = full[2]["stages"][2]
        assert [entry[0] for entry in layers.values()] == [48, 80, 192, 192, 192, 48]


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_repeated_discrete_state_isolated_from_consumers(backend):
    class Layer(nn.Module):
        def forward(self, x):
            return x, torch.tensor([0])

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer(), Layer()])

        def forward(self, x):
            for layer in self.layers:
                x, indices = layer(x)
                x = x.index_select(0, indices)
                indices.add_(10)
            return x

    assert profile(Stack(), (torch.ones(1, 2),), backend=backend, repeat_blocks=True) == (0, 0)


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_loop_custom_rule_preserves_visit_ownership(backend):
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x, cache_idx):
            return self.proj(x) if cache_idx else x

    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer(), Layer()])

        def forward(self, x):
            for i in (0, 1, 2, 1, 2):
                x = self.layers[i](x, cache_idx=i % 2)
            return x

    def count(module, inputs, output):
        module.total_ops += 5 + inputs[1]

    model = Stack()
    inputs = (torch.ones(2, 4),)
    for rules, expected in [({}, 64), ({Layer: count}, 27)]:
        opts = {"backend": backend, "ret_layer_info": True, "custom_ops": rules, "verbose": False}
        full = profile(model, inputs, **opts)
        assert full[:2] == (expected, 60)
        assert profile(model, inputs, repeat_blocks=True, **opts) == full


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_late_cache_argument_rejected_and_loop_restored(backend):
    class Layer(nn.Module):
        def forward(self, x, use_cache=False):
            assert not use_cache
            return x

    class Loop(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer()])

        def forward(self, x):
            x = self.layers[1](self.layers[0](x))
            return self.layers[1](x, True)

    model = Loop()
    model.layers[0].eval()
    original = [(m, m.training) for m in model.modules()]
    with pytest.raises(ValueError, match="use_cache=False"):
        profile(model, (torch.ones(1, 2),), backend=backend, repeat_blocks=True)
    assert [(m, m.training) for m in model.modules()] == original
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m, _ in original)
