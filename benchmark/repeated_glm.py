"""Check GLM-5.4 profiling across two passes through the same 28 decoder layers."""

from benchmark._repeated_moe import parse_args, run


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
    )


if __name__ == "__main__":
    main()
