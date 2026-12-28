"""Compare full and repeated-block profiling on Qwen3.8-27B without a checkpoint."""

import argparse
import gc
import statistics
import time
from collections import Counter

import torch
import transformers

from thop import profile
from thop.repeated import representative_blocks

MODEL = "Qwen/Qwen3.8-27B"


def build(config, selective):
    torch.manual_seed(0)
    with torch.device("meta" if selective else "cuda"):
        model = transformers.AutoModelForImageTextToText.from_config(
            config, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
    if selective:
        # Qwen has untied weights. Initialize everything outside the decoder
        # stack (including vision), plus one decoder per distinct structure.
        with representative_blocks(model), torch.device("cuda"):
            model.to_empty(device="cuda")
            model.apply(model._init_weights)
    return model.eval()


def measure(model, layers, inputs, backend, mode, runs):
    options = {"backend": backend, "verbose": False, "repeat_blocks": mode != "full"}
    indices = {block: i for i, block in enumerate(layers)}
    calls = []

    def record(module, args):
        if module in indices:
            calls.append(indices[module])

    # Observe the warmup only. Time ordinary profile() calls below.
    with torch.nn.modules.module.register_module_forward_pre_hook(record):
        reference = profile(model, inputs, ret_layer_info=True, **options)
    assert calls == (list(range(64)) if mode == "full" else [0, 3]), calls
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(runs):
        start = time.perf_counter()
        totals = profile(model, inputs, **options)
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
        assert totals == reference[:2]
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(
        f"{backend:18} {mode:10} {len(calls):2} blocks  "
        f"{totals[0]:,.0f} ops  {totals[1]:,} params  "
        f"{statistics.median(elapsed) * 1000:8.2f} ms  {peak:.3f} GiB peak",
        flush=True,
    )
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=MODEL, help="Qwen3.8-27B Hub ID or local config directory")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--selective-only", action="store_true", help="Skip the 51 GiB baseline")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    config = transformers.AutoConfig.from_pretrained(args.config)
    tokens = torch.ones(1, 128, device="cuda", dtype=torch.long)
    inputs = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), "use_cache": False}
    print(torch.cuda.get_device_name(), torch.__version__, transformers.__version__)
    print(Counter(config.text_config.layer_types))
    references = {}
    for selective in ([True] if args.selective_only else [False, True]):
        model = build(config, selective)
        # Independently identify Qwen's decoder list for the call-count check.
        (layers,) = (m for m in model.get_decoder().modules() if isinstance(m, torch.nn.ModuleList))
        resident = [i for i, block in enumerate(layers) if next(block.parameters()).is_cuda]
        print(f"{len(resident)}/{len(layers)} decoder blocks on GPU", flush=True)
        for backend in ("ModuleHook", "TorchDispatchMode"):
            if not selective:
                references[backend] = measure(model, layers, inputs, backend, "full", args.runs)
            mode = "selective" if selective else "repeated"
            result = measure(model, layers, inputs, backend, mode, args.runs)
            if backend in references:
                # Check every layer, including attribution outside the stack.
                assert result == references[backend]
        del model, layers
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
