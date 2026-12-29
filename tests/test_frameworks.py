"""Small, randomly initialized models. No downloaded weights or tokenizers."""

import pytest
import torch

from thop import profile, profile_origin


def check_model(model, inputs, expected, dispatch_adds=0):
    keys = list(model.state_dict())
    for backend in ("ModuleHook", "TorchDispatchMode"):
        macs, params = profile(model, inputs, verbose=False, backend=backend)
        assert macs == expected + (dispatch_adds if backend == "TorchDispatchMode" else 0), backend
        assert params == sum(p.numel() for p in model.parameters()), backend
        assert list(model.state_dict()) == keys
        assert model.training


def test_resnet50():
    models = pytest.importorskip("torchvision.models")
    model = models.resnet50(weights=None)
    check_model(model, (torch.randn(1, 3, 224, 224),), 4_111_514_624, dispatch_adds=sum(
        blocks * channels * size * size / 2
        for blocks, channels, size in [(3, 256, 56), (4, 512, 28), (6, 1024, 14), (3, 2048, 7)]
    ))


def test_vision_transformer():
    vit = pytest.importorskip("torchvision.models.vision_transformer")
    model = vit.VisionTransformer(
        image_size=16,
        patch_size=8,
        num_layers=1,
        num_heads=2,
        hidden_dim=8,
        mlp_dim=16,
        num_classes=3,
    )
    # Four patches and one class token.
    patches = 4 * 8 * 3 * 8 * 8
    attention = 4 * 5 * 8 * 8 + 2 * 5 * 5 * 8
    mlp = 2 * 5 * 8 * 16
    norms = 3 * (7 * 5 * 8 + 2 * 5) / 2
    check_model(model, (torch.randn(1, 3, 16, 16),), patches + attention + mlp + norms + 8 * 3,
                dispatch_adds=3 * 5 * 8 / 2)  # Position embedding and two residual sums.


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("architecture", ["bert", "gpt2"])
def test_transformers(architecture, backend):
    hf = pytest.importorskip("transformers")
    config = {"vocab_size": 32, "attn_implementation": backend}
    if architecture == "bert":
        model = hf.BertModel(
            hf.BertConfig(
                **config,
                hidden_size=8,
                num_attention_heads=2,
                num_hidden_layers=1,
                intermediate_size=16,
            )
        )
        head = 8 * 8  # pooler
    else:
        model = hf.GPT2LMHeadModel(
            hf.GPT2Config(
                **config,
                n_embd=8,
                n_head=2,
                n_layer=1,
                n_inner=16,
                bos_token_id=1,
                eos_token_id=2,
                use_cache=False,
            )
        )
        assert model.lm_head.weight is model.transformer.wte.weight
        head = 4 * 8 * 32

    tokens = torch.ones(1, 4, dtype=torch.long)
    inputs = hf.BatchEncoding({"input_ids": tokens, "attention_mask": tokens})
    attention = 4 * 4 * 8 * 8 + 2 * 4 * 4 * 8
    mlp = 2 * 4 * 8 * 16
    norms = 3 * (7 * 4 * 8 + 2 * 4) / 2
    check_model(model, inputs, attention + mlp + norms + head,
                dispatch_adds=64 if architecture == "bert" else 80)
    # BERT: two embedding sums and two residuals, each 32 elements / 2.
    # GPT-2: embedding + two residuals, plus a 64-element attention mask sum / 2.


def test_llama_grouped_query_attention():
    hf = pytest.importorskip("transformers")
    model = hf.LlamaForCausalLM(
        hf.LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            use_cache=False,
            attn_implementation="sdpa",
        )
    )
    # K and V use half the projection width. Both attention products use all heads.
    projections = 8 * 16 * (16 + 8 + 8 + 16)
    attention = 2 * 8 * 8 * 16
    mlp = 3 * 8 * 16 * 32
    head = 8 * 16 * 64
    # Two RMSNorms in the decoder layer and one before the LM head.
    norms = 3 * (2 * 8 * 16 + 8)
    check_model(
        model,
        {"input_ids": torch.ones(1, 8, dtype=torch.long)},
        projections + attention + mlp + head + norms,
        dispatch_adds=2 * 8 * 16 / 2 + (8 * 16 + 8 * 8) / 2,
        # Two residuals plus the Q/K rotary embedding sums.
    )


@pytest.mark.parametrize("backend", ["ModuleHook", "TorchDispatchMode"])
def test_llama_rms_norm_attribution_and_override(backend):
    llama = pytest.importorskip("transformers.models.llama.modeling_llama")
    norm = llama.LlamaRMSNorm(4)
    x = torch.ones(2, 3, 4)
    # Six rows, each with 4 squares, 4 mean operations, epsilon and rsqrt,
    # 4 normalization multiplies and 4 learned weight multiplies.
    assert profile(norm, {"hidden_states": x}, backend=backend) == (54, 4)
    model = torch.nn.Sequential(norm, norm)
    assert profile(model, (x,), backend=backend, ret_layer_info=True) == (
        108, 4, {"0": (108, 4, {})}
    )

    def custom(module, inputs, output):
        module.total_ops += 7

    assert profile(model, (x,), backend=backend, custom_ops={type(norm): custom}) == (14, 4)


@pytest.mark.parametrize("profiler", [profile, profile_origin])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_clip_parameter_totals(profiler, backend):
    hf = pytest.importorskip("transformers")
    model = hf.CLIPModel(hf.CLIPConfig(
        text_config={
            "vocab_size": 32, "hidden_size": 8, "intermediate_size": 16,
            "num_hidden_layers": 1, "num_attention_heads": 2,
            "max_position_embeddings": 4, "bos_token_id": 1,
            "eos_token_id": 2, "pad_token_id": 0,
        },
        vision_config={
            "hidden_size": 8, "intermediate_size": 16,
            "num_hidden_layers": 1, "num_attention_heads": 2,
            "image_size": 16, "patch_size": 8,
        },
        projection_dim=4, attn_implementation=backend,
    )).eval()
    inputs = {
        "input_ids": torch.tensor([[1, 7, 2, 0], [1, 8, 2, 0]]),
        "pixel_values": torch.ones(2, 3, 16, 16),
    }
    keys = list(model.state_dict())
    first = profiler(model, inputs, verbose=False)
    assert profiler(model, inputs, verbose=False) == first
    # Vision: 1,584 embedding + 600 encoder + 32 pre/post norm parameters.
    # Text: 288 embedding + 600 encoder + 16 final norm parameters.
    # Two 8x4 projections and the root logit-scale scalar complete the model.
    assert first[1] == 2_216 + 904 + 2 * 32 + 1 == 3_185
    assert profiler(model.vision_model, {"pixel_values": inputs["pixel_values"]}, verbose=False)[1] == 2_216
    assert profiler(model.text_model, {"input_ids": inputs["input_ids"]}, verbose=False)[1] == 904
    assert list(model.state_dict()) == keys
    assert not any("total_ops" in m._buffers or "total_params" in m._buffers for m in model.modules())
