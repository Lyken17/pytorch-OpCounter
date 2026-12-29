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
| ModuleHook | 115.14 ms | 16.65 ms | 17.40 ms | 3,304,574,681,088 |
| TorchDispatchMode | 168.18 ms | 17.37 ms | 17.48 ms | 3,304,832,237,568 |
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
| TorchDispatchMode | 128 | 2,139,988,426,752 | 2.957 s | 0.816 s | 3.62× |
| ModuleHook | 128 | 2,139,552,219,136 | 1.859 s | 0.536 s | 3.47× |
| TorchDispatchMode | 1 | 2,055,925,399,552 | 3.111 s | 0.831 s | 3.74× |
| ModuleHook | 1 | 2,055,489,191,936 | 2.023 s | 0.537 s | 3.77× |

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

Both backends agree down to individual submodules, in full and selective runs.
Times are medians of three synchronized profile calls after warmup on an
RTX PRO 6000 Blackwell Server Edition, PyTorch 2.16.0+cu132 and Transformers
5.28.0.dev0.

| Backend | Logits positions | MAC-based ops in both modes | Full (106 calls) | Selective (8 calls) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| TorchDispatchMode | 128 | 7,099,187,937,280 | 7.454 s | 0.446 s | 16.71× |
| ModuleHook | 128 | 7,099,187,937,280 | 5.032 s | 0.310 s | 16.23× |
| TorchDispatchMode | 1 | 6,978,336,931,840 | 7.428 s | 0.454 s | 16.36× |
| ModuleHook | 1 | 6,978,336,931,840 | 5.138 s | 0.314 s | 16.36× |

Peak allocated CUDA memory fell from 53.995 GiB to 24.388 GiB (54.8%) with
selective allocation. Both backends count the same 21 indexer LayerNorm
calls. Each normalizes 128 groups of width 128 with weight and bias.
Functional LayerNorm coverage adds `21 × (7 × 128 × 128 / 2 + 128) = 1,206,912`
MAC-equivalents to ModuleHook and closes the gap with dispatch.

### FLOPs validation

The benchmark runs [PyTorch's FlopCounterMode](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/flop_counter.py)
on a separate full forward outside the timed region. For this eager text
model it counts matrix products at two FLOPs per MAC. THOP also estimates
normalization work. The benchmark calculates that term independently from
the config and checks the sum against both profilers.

| Logits positions | PyTorch matrix FLOPs | Normalization FLOPs | THOP MAC-based ops × 2 | Difference after including norms |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 14,197,559,656,448 | 816,218,112 | 14,198,375,874,560 | 0 |
| 1 | 13,955,857,645,568 | 816,218,112 | 13,956,673,863,680 | 0 |

The normalization term covers four weighted RMSNorms per decoder visit, one
final RMSNorm, two unweighted loop-gate RMSNorms and 21 indexer LayerNorms.
These totals describe the covered operations. They omit scalar work such as
routing, softmax and activation functions. Keeping only the last logit saves
127 output projections. Both rows still include the whole 128-token prefill.

With all logits, the result is **110.9248 GFLOPs per input token**.
[LLM Anatomy](https://www.llmanatomy.com/model/glm-5.4/#flops) estimates
**110.9 GFLOPs/token** for the weight term alone. The unrounded estimate
(`2 × 55,428,237,314`) is about 0.062% below our total. This close agreement
partly reflects offsetting differences in what is counted.
[Closing the Loop, Table 24](https://arxiv.org/pdf/2610.00673v3#page=30)
uses the same general 2N approximation for other looped models, counting
repeated layer applications and excluding attention scores.
[Z.ai's GLM-5.4 description](https://docs.z.ai/guides/llm/glm-5.4) confirms
that the second pass reuses first-pass indices. Its training comparison
concerns a 30B experiment.

The following breakdown uses the [pinned Transformers forward](https://github.com/huggingface/transformers/blob/c9a275744daae829fea9af9917d3342a50f50fb3/src/transformers/models/glm_loop/modeling_glm_loop.py#L398-L445).
The linear projections include the vocabulary head, 106 layer visits,
103 MoE calls and 21 indexers. The implementation expands the first KV bank
again on the second visit and computes both attention products over both banks.

| Work per input token with all logits | MAC-equivalents |
| --- | ---: |
| Linear projections, including the head | 54,475,042,816 |
| Extra prefix KV projection on 28 visits | 411,041,792 |
| Attention score and value products | 562,036,736 |
| Indexer score and head-weight products | 11,096,064 |
| Normalizations | 3,188,352 |
| **Total** | **55,462,405,760** |

The published N can be reconstructed from its active-parameter table as
`41,250,542,594 + 28 × 506,346,240`. Despite the site's stated exclusion
of embedding lookups, this arithmetic retains 951,582,720 input embedding
entries. Removing those and 1,611,778 non-matrix entries (normalization
parameters, router corrections and gate biases) gives the linear projection
row. The remaining rows account for the difference to the measured total.

### Small GLM on CPU

The CPU regression uses a randomly initialized `GlmLoopForCausalLM` with
4 prelude layers, 8 loop layers and 2 final layers. It processes one sequence
of 12 tokens at hidden width 32 with eager attention and experts, cache
disabled and all logits retained. Each row uses the same model for both
backends, full and repeated profiling, and both `no_grad()` and
`inference_mode()`. All eight layer reports per row match exactly.

| Loop passes | Previous dispatch MACs under `no_grad()` | MACs now, both backends | Parameters | PyTorch matrix FLOPs + normalization FLOPs |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3,626,472 | 3,627,648 | 202,954 | 7,145,280 + 110,016 = 7,255,296 |
| 3 | 5,021,160 | 5,022,924 | 202,987 | 9,898,560 + 147,288 = 10,045,848 |
| 4 | 6,415,848 | 6,418,200 | 203,020 | 12,651,840 + 184,560 = 12,836,400 |

On PyTorch 2.16, CPU `no_grad()` decomposes each functional gate RMSNorm.
Dispatch now counts the unweighted normalization once per pass, adding
`12 × (3 × 32 / 2 + 1) = 588` MAC-equivalents. The parameter counts stay
unchanged. The independent check above gives exactly twice the new MAC
totals for all three models. To reproduce the backend comparison, use the
pinned Transformers source above. The test skips when `glm_loop` is unavailable.

```bash
PYTHONPATH="$root/tf:$PWD" python -m pytest -q tests/test_repeated.py -k glm_loop_cpu
```
