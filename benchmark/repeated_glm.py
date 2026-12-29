"""Check GLM-5.4 profiling across two passes through the same 28 decoder layers."""

import torch

from benchmark._repeated_moe import parse_args, run


def normalization_flops(config, tokens):
    """Count scalar normalization work separately from PyTorch's matrix FLOPs."""
    # Four weighted RMSNorms per decoder visit, plus the final text norm.
    width = config.hidden_size
    channels = 2 * width + config.q_lora_rank + config.kv_lora_rank
    decoder = config.effective_num_hidden_layers * (4 * channels + 4 * 2)
    final = 4 * width + 2
    # Gates have no learned RMSNorm scale. Only first-pass indexers compute
    # a fresh key, normalized with LayerNorm weight and bias.
    gates = config.loop_cycles * (3 * width + 2)
    indexers = config.indexer_types.count("full") * (7 * config.index_head_dim + 2)
    return tokens * (decoder + final + gates + indexers)


def verify(model, inputs, results, selective):
    """Compare both layer trees and independently count the full eager forward."""
    assert results["ModuleHook"] == results["TorchDispatchMode"]
    if selective:
        return

    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(**inputs)
    products = counter.get_total_flops()
    norms = normalization_flops(model.config.text_config, inputs["input_ids"].numel())
    total = 2 * results["ModuleHook"][0]
    print(f"PyTorch {products:,} matrix FLOPs + {norms:,} normalization FLOPs = {total:,.0f}")
    assert products + norms == total, (products, norms, total)


def main():
    args = parse_args(__doc__, "Local GLM-5.4-BF16 config directory")
    from transformers.models.glm_loop import modeling_glm_loop

    # Layers 26–53 reuse their first pass's KV and Top-K on the second visit.
    # Selective mode executes each distinct call on one of layers 0, 3 and 6.
    run(
        args,
        modeling_glm_loop.GlmLoopForConditionalGeneration,
        full_calls=list(range(54)) + list(range(26, 78)),
        selective_calls=[0, 0, 3, 6, 6, 3, 6, 3],
        verify=verify,
    )


if __name__ == "__main__":
    main()
