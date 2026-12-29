"""Check repeated-block profiling on DeepSeek-V4.1-Flash with synthetic BF16 weights."""

import argparse
import gc
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
import transformers.models
from torch import nn

from thop import profile
from thop.repeated import representative_blocks


def load_modeling(root):
    # Transformers 5.27.1 needs the two local modules from upstream PR #50919.
    transformers.models.__path__.insert(0, str(root))
    try:
        from transformers.models.deepseek_v41 import modeling_deepseek_v41
    finally:
        transformers.models.__path__.pop(0)
    if Path(modeling_deepseek_v41.__file__).resolve().parent != root / "deepseek_v41":
        raise ImportError("Expected the local deepseek_v41 implementation from PR #50919")
    return modeling_deepseek_v41


def allocate(model):
    # Keep all 384 experts in one bank shared across layers. Each Engram
    # table expands one randomly initialized row across all hash buckets.
    bank, restore = {}, []
    for name, param in list(model.named_parameters()):
        if not name.endswith((".experts.gate_up_proj", ".experts.down_proj", ".ngram_embedding.weight")):
            continue
        path, key = name.rsplit(".", 1)
        module = model.get_submodule(path)
        if key == "weight":
            source, storage = module, param[:1]
        elif key in bank:
            source, storage = bank[key], param[:0]
        else:
            bank[key] = module
            continue
        restore.append((module, key, source, param.shape))
        setattr(module, key, nn.Parameter(storage, requires_grad=False))

    with torch.device("cuda"), torch.no_grad():
        model.to_empty(device="cuda")
        model.apply(model._init_weights)
        for module, key, source, shape in restore:
            # Preserve logical parameter identities and the full routing graph.
            view = getattr(source, key).expand(shape)
            setattr(module, key, nn.Parameter(view, requires_grad=False))


def build(root, modeling, selective):
    torch.manual_seed(0)
    config = modeling.DeepseekV41Config.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        model = modeling.DeepseekV41ForCausalLM._from_config(
            config, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager"
        )
    shapes = {name: p.shape for name, p in model.named_parameters()}
    with representative_blocks(model) if selective else nullcontext():
        allocate(model)
    assert shapes == {name: p.shape for name, p in model.named_parameters()}
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_file=str(root / "tokenizer.json"))
    model.set_ngram_token_map(tokenizer)
    return model.eval()


def measure(model, inputs, backend, selective, runs):
    indices = {layer.self_attn: i for i, layer in enumerate(model.model.language_model.layers)}
    calls, logits = [], []

    def observe(module, args, output):
        if module in indices:
            calls.append(indices[module])
        if module is model:
            logits.append(output.logits)

    options = {"backend": backend, "repeat_blocks": selective, "verbose": False}
    with nn.modules.module.register_module_forward_hook(observe):
        result = profile(model, inputs, ret_layer_info=True, **options)
    macs, params, _ = result
    assert calls == ([0, 1, 2, 3, 8, 9, 14, 15, 20, 21, 24] if selective else list(range(40))), calls
    assert params == sum(p.numel() for p in model.parameters())
    positions = inputs["logits_to_keep"] or inputs["input_ids"].shape[1]
    assert logits[0].shape[1] == positions
    assert logits[0].isfinite().all()
    logits.clear()

    # Time ordinary profile calls after checking execution and layer details.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(runs):
        start = time.perf_counter()
        totals = profile(model, inputs, **options)
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
        assert totals == (macs, params)
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"{backend:18} {len(calls):2} blocks  {positions:3} logits positions  "
        f"{macs:,.0f} ops  {params:,} params  {statistics.median(elapsed):.3f} s  {peak:.3f} GiB peak",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Trusted local config, tokenizer and model code"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--selective-only", action="store_true", help="Skip the 40-layer baseline")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    root = args.config.resolve()
    modeling = load_modeling(root)
    print(torch.cuda.get_device_name(), torch.__version__, transformers.__version__)
    ids = torch.arange(100, 228, device="cuda").unsqueeze(0)
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
    references = {}
    for selective in ([True] if args.selective_only else [False, True]):
        model = build(root, modeling, selective)
        for keep in (0, 1):
            inputs["logits_to_keep"] = keep
            for backend in ("TorchDispatchMode", "ModuleHook"):
                result = measure(model, inputs, backend, selective, args.runs)
                if not selective:
                    references[backend, keep] = result
                elif references:
                    assert result == references[backend, keep], (backend, keep)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
