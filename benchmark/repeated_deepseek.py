"""Check repeated-block profiling on DeepSeek-V4.1-Flash with synthetic BF16 weights."""

from pathlib import Path

import transformers.models

from benchmark._repeated_moe import parse_args, run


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


def main():
    args = parse_args(__doc__, "Trusted local config, tokenizer and model code")
    modeling = load_modeling(args.config)

    def prepare(model):
        tokenizer = transformers.PreTrainedTokenizerFast(
            tokenizer_file=str(args.config / "tokenizer.json")
        )
        model.set_ngram_token_map(tokenizer)

    run(
        args,
        modeling.DeepseekV41ForCausalLM,
        full_calls=list(range(40)),
        selective_calls=[0, 1, 2, 3, 8, 9, 14, 15, 20, 21, 24],
        prepare=prepare,
    )


if __name__ == "__main__":
    main()
