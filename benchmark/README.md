# MAC-based estimates and scalar FLOPs

Both benchmark scripts display the first value returned by `profile` under
**MAC-based ops(G)**. They do not display a complete scalar FLOPs count. See the
[counting convention](../README.md#macs-flops-and-bias-additions) for dense
products, bias additions and operator-specific estimates.

A multiply-accumulate (MAC) combines multiplication with accumulation. For a
dense matrix-vector product with `m` outputs and reduction length `n`, THOP
counts `m * n` MACs. Vectorization or parallelizing the reduction does not change
that logical count. A separate bias addition is not another MAC, although the
bias parameter is included in the model's parameter count.

Using two scalar FLOPs per MAC is a convention, not a universal conversion:

- Two-per-MAC arithmetic gives `2 * m * n` FLOPs for the product estimate, plus
  `m` additions if bias is counted separately.
- A minimal scalar dot product uses `n` multiplications and `n - 1` reduction
  additions per output, plus one addition if biased. This is a different
  convention from counting an accumulation for every product.
- Normalization contributes its documented MAC-equivalent estimate, including
  affine operations. Other hooks retain their own estimates and coverage.
  Multiplying the complete model total by two does not make it an exact FLOPs
  count or account for operations absent from the profiling rules.

For the convolution example in issue #231, THOP returns **2,160 MACs**, with
**80 separate bias additions** excluded from that dense count. The value 2,240
mixes MACs and additions. Under two-per-MAC arithmetic plus separate bias the
estimate is 4,400 scalar FLOPs; a direct scalar dot-product convention gives
4,320. State the convention when comparing numbers from other profilers.

For current classifier estimates, run:

```bash
python -m benchmark.evaluate_famous_models resnet50 vit_b_16
```

Use `macs, params = profile(...)` in examples. The convolution calculator is
`calculate_conv_macs`; the old `calculate_conv2d_flops` name is deprecated and
continues returning MACs for compatibility.

## Repeated decoder blocks

Run the [Qwen3.8-27B benchmark](repeated_qwen.py) from the repository root
with Transformers and a CUDA build of PyTorch. The first command needs room
for the full model. The second runs only the low-memory case.

```bash
python -m benchmark.repeated_qwen --runs 21
python -m benchmark.repeated_qwen --selective-only
```

The script downloads only the [configuration](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json).
Use `--config /path/to/directory` with a local `config.json` to run offline.
It initializes BF16 weights, profiles one text sequence of 128 tokens with
SDPA and caching disabled, and counts all 27,356,728,560 parameters including
the vision encoder. Both `representative_blocks(model)` and
`profile(..., repeat_blocks=True)` discover the decoder stack automatically.
On a full run the script checks the executed block indices and compares both
optimized profiles against each backend's baseline down to individual layers.

| Backend | Full forward | Skip 62 blocks | Skip and allocate selectively | MAC-based ops in all three runs |
| --- | ---: | ---: | ---: | ---: |
| ModuleHook | 140.26 ms | 16.90 ms | 15.98 ms | 3,304,574,681,088 |
| TorchDispatchMode | 155.15 ms | 16.07 ms | 16.39 ms | 3,304,832,237,568 |
| Peak allocated CUDA memory | 51.061 GiB | 51.061 GiB | 7.107 GiB | |

Times are medians of 21 CUDA-synchronized `profile` calls after a warmup,
excluding model construction. Peak memory uses `torch.cuda.max_memory_allocated`
and includes the resident weights. This run used an RTX PRO 6000 Blackwell
Server Edition, PyTorch 2.16.0+cu132, Transformers 5.27.1 and the PyTorch
fallbacks for causal convolution and gated delta attention. Dispatch also
counts the functional depthwise convolution in each linear-attention layer,
which explains the difference of `48 × 10,240 × 131 × 4 = 257,556,480` ops.

During selective allocation, `representative_blocks` temporarily replaces
duplicates with parameterless modules, so `to_empty` allocates only decoder
blocks 0 and 3 plus all modules outside the stack. The example uses Qwen's
weight initializer. Other architectures need their own initialization,
including buffers. This helper rejects tied weights because `to_empty` can
break sharing. The resulting partial model is for profiling only.
