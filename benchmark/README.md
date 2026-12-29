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

## DeepSeek-V4.1-Flash

[This benchmark](repeated_deepseek.py) tests a decoder that returns four values
per block. With `repeat_blocks=True`, THOP runs layers 0, 1, 2, 3, 8, 9, 14, 15,
20, 21 and 24. This includes every layer that writes shared KV data. At skipped
positions the hidden tensor, mixing weights, selected entries and candidate
mask pass through from the current call. After profiling, the script checks
all 40 layer entries and the rest of the model against a full forward.

The benchmark uses the [official config and tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
and the Python model definition from [Transformers PR #50919](https://github.com/huggingface/transformers/pull/50919).
Transformers 5.27.1 needs the two additional modules below. The script imports
code from the supplied directory, so use a trusted copy. From the THOP root,
fetch the tested revisions without downloading checkpoint weights.

```bash
root=$(mktemp -d)
mkdir "$root/deepseek_v41"
hf=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/314113f8a7dadb388215396ba5fbee2c610a04d6
src=https://raw.githubusercontent.com/huggingface/transformers/70b5d2c224b0d271593314bba508c50e1a6d476e/src/transformers/models/deepseek_v41
for file in config.json tokenizer.json; do
    curl -fsSL "$hf/$file" -o "$root/$file"
done
for file in configuration_deepseek_v41.py modeling_deepseek_v41.py; do
    curl -fsSL "$src/$file" -o "$root/deepseek_v41/$file"
done
python -m benchmark.repeated_deepseek --config "$root" --runs 3
```

Use `--selective-only` to skip the baseline. Both modes keep the original
parameter shapes and use synthetic BF16 weights. The 40 layers share storage
for one bank of 384 distinct experts. Each Engram table expands one random
row across its hash buckets. The model still routes six experts per token
plus the shared expert. The logical parameter count of 748,979,922,544
includes vision and Engram and excludes the DSpark draft model.

The input is one sequence of 128 text tokens, with eager attention and
experts and the generation cache disabled. Both output settings process all
128 input tokens. Only the number of positions sent to the vocabulary
projection changes. The results describe this eager implementation with
simulated weights and do not measure production serving performance.

On an RTX PRO 6000 Blackwell Server Edition with PyTorch 2.16.0+cu132 and
Transformers 5.27.1, the two modes matched on every layer, total operation
count and parameter count within each backend. Times are medians of three
synchronized profile calls after warmup, excluding model initialization.

| Backend | Logits positions | MAC-based ops in both modes | Full (40 layers) | Selective (11 layers) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| TorchDispatchMode | 128 | 2,139,988,426,752 | 2.584 s | 0.717 s | 3.60× |
| ModuleHook | 128 | 2,139,552,219,136 | 1.834 s | 0.516 s | 3.55× |
| TorchDispatchMode | 1 | 2,055,925,399,552 | 2.730 s | 0.712 s | 3.83× |
| ModuleHook | 1 | 2,055,489,191,936 | 1.840 s | 0.579 s | 3.18× |

Peak allocated CUDA memory fell from 41.951 GiB to 32.946 GiB (21.5%) with
selective allocation. The backend difference of 436,207,616 ops comes from
eight functional `einsum` calls in the indexers that only dispatch counts.

## GLM-5.4

[GLM-5.4](https://huggingface.co/zai-org/GLM-5.4-BF16) has 78 physical
decoder layers. Layers 26–53 run twice. On the second visit, attention reads
the first visit's keys, values and Top-K indices and uses a longer context.
Simply doubling the first visit's MACs would miscount this work.

The [benchmark](repeated_glm.py) uses the original Transformers forward.
With `repeat_blocks=True`, THOP selects layers 0, 3 and 6 as representatives
and executes them in the order 0, 0, 3, 6, 6, 3, 6, 3. The first two calls
differ because only the second receives previous Top-K indices. The last four
calls measure the two MoE structures on both visits to the loop. THOP assigns
the resulting costs to the physical layers that requested them.

The script compares the entire per-layer report, including submodules, against
a 106-call full forward. Both modes count 744,032,920,834 logical parameters,
including the vision encoder. The Transformers model excludes the extra MTP
prediction layer. The benchmark uses synthetic BF16 weights with a single bank
of 256 distinct routed experts shared across layers. Each token uses eight
routed experts and one shared expert. Both modes keep the full tensor shapes.

### Reproduce

Use a CUDA environment with the Transformers dependencies installed. These
commands pin the [official configuration](https://huggingface.co/zai-org/GLM-5.4-BF16/blob/a546af7b525aac32187222e5fcff6a67ed960a08/config.json)
and [Transformers PR #52355](https://github.com/huggingface/transformers/pull/52355).
Run them from the THOP root after reviewing the upstream code.

```bash
root=$(mktemp -d)
mkdir "$root/tf"
hf=https://huggingface.co/zai-org/GLM-5.4-BF16/resolve/a546af7b525aac32187222e5fcff6a67ed960a08
src=https://codeload.github.com/huggingface/transformers/tar.gz/c9a275744daae829fea9af9917d3342a50f50fb3
curl -fsSL "$hf/config.json" -o "$root/config.json"
curl -fsSL "$src" | tar -xz -C "$root/tf" --strip-components=2 --wildcards '*/src/transformers/*'
PYTHONPATH="$root/tf:$PWD" python -m benchmark.repeated_glm --config "$root" --runs 3
```

Use `--selective-only` to skip the full baseline. Both output settings
process one sequence of 128 text tokens, with eager attention, eager experts
and the generation cache disabled. Only the vocabulary projection changes.
The timings measure profiling with synthetic weights and shared storage.
They exclude initialization and do not represent production inference speed.

### Results

All four comparisons matched the full run down to individual submodules.
Times are medians of three synchronized profile calls after warmup on an
RTX PRO 6000 Blackwell Server Edition, PyTorch 2.16.0+cu132 and Transformers
5.28.0.dev0.

| Backend | Logits positions | MAC-based ops in both modes | Full (106 calls) | Selective (8 calls) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| TorchDispatchMode | 128 | 7,099,187,937,280 | 6.677 s | 0.384 s | 17.39× |
| ModuleHook | 128 | 7,099,186,730,368 | 5.230 s | 0.301 s | 17.38× |
| TorchDispatchMode | 1 | 6,978,336,931,840 | 6.867 s | 0.393 s | 17.47× |
| ModuleHook | 1 | 6,978,335,724,928 | 5.223 s | 0.304 s | 17.18× |

Peak allocated CUDA memory fell from 53.995 GiB to 24.388 GiB (54.8%) with
selective allocation. Both backends now count 425 calls to `GlmLoopRMSNorm`,
adding 404,542,592 MAC-equivalents to each result. ModuleHook also picks up
two functional RMSNorm calls before the loop gates, adding 2,359,552 more.
Dispatch already counted those calls. The remaining difference comes from 21
indexer LayerNorm calls that only dispatch counts, or `21 × 57,472 = 1,206,912`
MAC-equivalents.
