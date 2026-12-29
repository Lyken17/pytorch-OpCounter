# THOP: PyTorch-OpCounter

## How to install 
    
`pip install thop` (now continously intergrated on [Github actions](https://github.com/features/actions))

OR

`pip install --upgrade git+https://github.com/Lyken17/pytorch-OpCounter.git`
    
## How to use 
* Basic usage 
    ```python
    import torch
    from torchvision.models import resnet50
    from thop import profile
    model = resnet50()
    input = torch.randn(1, 3, 224, 224)
    macs, params = profile(model, inputs=(input, ))
    ```    

* Define a custom MAC rule for a module.
    ```python
    import torch
    from thop import profile

    def count_linear(module, inputs, output):
        module.total_ops += output.numel() * module.in_features

    layer = torch.nn.Linear(4, 4, bias=False)
    model = torch.nn.Sequential(layer, layer)
    macs, params = profile(model, (torch.ones(1, 4),), custom_ops={torch.nn.Linear: count_linear})
    # Two calls cost 32 MACs and share the same 16 parameters.
    ```

    Update only `module.total_ops` in a custom rule. THOP counts unique registered
    parameters from `model.parameters()`, including frozen and unused weights.
    The temporary `module.total_params` attribute is available for compatibility.
    Leaving it nonzero has no effect on the result and triggers one `UserWarning`
    per profiling call, even if a layer runs multiple times.
    
* Improve the output readability

    Call `thop.clever_format` to give a better format of the output.
    ```python
    from thop import clever_format
    macs, params = clever_format([macs, params], "%.3f")
    ```    
    
## Choosing a profiling backend

By default, `profile` runs one evaluation forward pass. Both backends return a MAC-based
operation estimate and a unique parameter count. Pass `ret_layer_info=True`
to also get the layer tree.

```python
import torch
from thop import profile

model = torch.nn.Linear(4, 3)
inputs = (torch.ones(2, 4),)
assert profile(model, inputs, backend="ModuleHook") == (24, 15)
assert profile(model, inputs, backend="TorchDispatchMode") == (24, 15)
```

- `ModuleHook` is the default. It combines module rules with selected Python
  functions. Set `count_functional=False` to use only module rules.
- `TorchDispatchMode` counts ATen operators on the executed path. For example,
  it sees functional convolutions and `einsum` contractions lowered to `bmm`.
  It requires functional counting and rejects `count_functional=False`.
  Use `report_missing=True` to list unregistered operators once per call.

In dispatch mode, module hooks track the active call stack. The innermost
module owns each operation. Parent totals include child costs once. A
`custom_ops` rule replaces all counting inside that module, including nested
rules. Each call to a shared module contributes separately. Aliases under the
same parent share one report entry.

The [operator registry](thop/dispatch.py) covers dense products, convolutions,
fused attention, common normalizations and selected pooling and activation
operators. A fused attention rule includes the two dense products. If PyTorch
decomposes attention, the matrix multiplication rules count them instead.
Transposed convolutions use the input spatial size in dispatch mode. The
module rule uses the output spatial size. Unregistered operators contribute
zero. Counts can vary with the kernels PyTorch selects.

Run `python -m benchmark.compare_backends` (optionally `--device cuda`) to
compare totals and print any differences in each module's own MACs. The
benchmark uses random FP32 weights and needs about 27 GB for the Llama-7B
weights alone. Input shapes are `1 × 3 × 224 × 224` for images and `1 × 128`
for tokens. With PyTorch 2.16.0, TorchVision 0.29.2 and Transformers 5.27.1,
the two backends agreed on CPU and CUDA.

| Model | ModuleHook MAC-based ops | TorchDispatchMode MAC-based ops | Parameters (both) |
| --- | ---: | ---: | ---: |
| ResNet-50 | 4,111,514,624 | 4,111,514,624 | 25,557,032 |
| ViT-B/16 | 17,577,071,549 | 17,577,071,549 | 86,567,656 |
| BERT-base | 11,182,820,480 | 11,182,820,480 | 109,482,240 |
| Llama-7B | 850,069,037,184 | 850,069,037,184 | 6,738,415,616 |

Llama-7B runs two RMSNorms per decoder layer and one final RMSNorm. With
32 layers, 128 tokens and hidden size 4,096, the 65 calls contribute
`65 * 128 * (2 * 4096 + 1) = 68,165,760` MAC-equivalents.

## MACs, FLOPs and bias additions

The first value from `profile` / `profile_origin`, conventionally named `macs`,
is a **MAC-based operation estimate**. The second is the number of unique model
parameters. A MAC is a multiply-accumulate operation; scalar FLOPs count
individual floating-point operations. The first return value is not a complete
scalar FLOPs count, and cross-library names such as "FLOPs" do not guarantee the
same convention.

| Rule | Contribution to the first return value | Separate bias addition |
| --- | --- | --- |
| Conv1d/2d/3d | `output.numel() * (in_channels / groups) * kernel_volume` MACs | Excluded |
| Linear / functional linear | `output.numel() * in_features` MACs | Excluded |
| Matrix products, including `addmm` | Dense product MACs | Bias/input addition and separate scaling excluded |
| Normalization | Logical FLOPs / 2, as detailed below | Affine operations included in that estimate |

Dense counts include the batch, sequence and spatial output dimensions. Bias
**parameters** still contribute to the parameter total. The bias rule above is
for dense products, not a blanket exclusion from every operator: other hooks,
such as recurrent, pooling and elementwise rules, retain their operator-specific
estimates. Benchmarks label the aggregate **MAC-based ops**, rather than FLOPs.
Legacy FX/ONNX profilers have separate rules.

For `Conv2d(3, 5, 3, bias=True)` and input `(1, 3, 6, 6)`, the output is
`(1, 5, 4, 4)`: 80 outputs, each with 27 products. THOP returns **2,160 MACs and
140 parameters**. Disabling bias keeps 2,160 MACs and changes the parameter count
to 135. There are also **80 separate bias additions**; adding these to the MAC
count gives 2,240 mixed operations, not 2,240 scalar FLOPs.

Converting to FLOPs requires an explicit arithmetic convention. Counting each
MAC as two FLOPs gives 4,320 for the dense product estimate; counting 80 bias
additions separately gives 4,400. A minimal scalar dot product instead uses 27
multiplications and 26 reduction additions per output, plus one bias addition,
giving `80 * (27 + 26 + 1) = 4,320` FLOPs. The two-per-MAC convention counts an
accumulation for every product, including the first. Kernel fusion and actual
instructions can differ. Multiplying a whole-model estimate by two therefore
does not guarantee complete or exact FLOPs.

The convolution helper is named `calculate_conv_macs`, covering 1D/2D/3D shapes.
`calculate_conv2d_flops` remains as a deprecated compatibility wrapper returning
the same MAC value; its historical `bias` argument remains ignored. Neither
helper returns scalar FLOPs.

## Transformers and attention

Pass a mapping such as a Hugging Face `BatchEncoding` to call `model(**inputs)`.
Tuples still call `model(*inputs)`. For example, this runs locally without weights
from the Hub.

```python
import torch
from transformers import BertConfig, BertModel
from thop import profile

model = BertModel(BertConfig(hidden_size=64, num_hidden_layers=2,
                             num_attention_heads=4, intermediate_size=128))
tokens = torch.ones(1, 16, dtype=torch.long)
macs, params = profile(model, {"input_ids": tokens, "attention_mask": tokens})

# Equivalent call with positional and keyword arguments:
macs, params = profile(model, (tokens,), kwargs={"attention_mask": tokens})
```

Use `kwargs=` to pass extra keyword arguments to the model alongside a tuple
or mapping of inputs. If both mappings supply the same name, Python raises
`TypeError` as it would for a direct call to the model.

- Parameters include frozen and unused weights. Shared parameters count once
  for the whole model. Per-layer counts include each layer's own subtree.
- The default `ModuleHook` backend counts dense matrix products (`@`, `matmul`, `mm`, `bmm`, `addmm`),
  functional linear projections, LayerNorm, RMSNorm and scaled dot-product
  attention in modules without a registered rule. Use `count_functional=False`
  for module rules only.
  A custom rule for a composite module should cover the entire module.
- Attention counts both dense products even for causal or masked inputs.
  `nn.MultiheadAttention` also includes its projections. These estimates exclude
  attention softmax, masking and scaling. Other functional operations such as
  `einsum` and third-party fused kernels may be missed.
- The older `profile_origin` entry point only applies leaf module rules.

### Profiling repeated decoder blocks (experimental)

Set `repeat_blocks=True` with either backend to find a stack of fixed-shape
blocks automatically. The same call works across different layer names.

```python
macs, params = profile(
    model,
    {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), "use_cache": False},
    repeat_blocks=True,
    backend="TorchDispatchMode",
    verbose=False,
)
```

THOP searches the decoder returned by `model.get_decoder()` when available,
otherwise the whole model. It looks for outermost `nn.ModuleList` containers
with repeated structures, ignoring nested lists such as experts inside a
block. If several stacks match, THOP uses the configured text layer count
(`num_hidden_layers`) to choose a unique match. If ambiguity remains, the
error lists the candidate paths. Pass an explicit path such as
`repeat_blocks="encoder.layer"` to select one. Omit the option or pass
`False` for a full forward.

THOP groups layers by module tree, public scalar and tuple settings, and the
shapes and dtypes of parameters and buffers. The first layer in each group
serves as its representative. For
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json),
the decoder cost is `48 × block[0] + 16 × block[3]`. The embedding, final norm
and output projection run normally.

Layers can run multiple times, even when only part of the stack loops. THOP
tracks the visit number of **each physical layer**. It measures the representative
again for a new visit or a different input signature, such as a second pass
with extra keys and values. `ret_layer_info=True` sums the visits under each
original layer. Parameters count once across visits and tied weights.

Each repeated layer must run at least once, with its representative called
first in the group. The block must take its hidden tensor first or as
`hidden_states=`. Its first output must preserve the hidden tensor's shape,
dtype and device. A block can also return auxiliary state, for example
`(hidden, mix, selected_indices, None)`. THOP preserves tuple, named tuple,
list and dict structure. For each auxiliary tensor it looks for the identical
input object, then a unique auxiliary input with matching shape, dtype and
device. Skipped calls pass through their own matching inputs. For fresh
outputs without a matching input, THOP uses zeros for floating-point tensors
and copies the representative's discrete values to preserve valid indices.
Keyword inputs named `mask` or ending in `_mask` require an exact alias to
pass through. Ambiguous matches and unmatched views into inputs raise an error.

Layers can read shared mappings, including `UserDict`. Layers that write
shared state must be structurally distinct so they run normally. Repeated
blocks must treat their inputs as read-only. THOP checks for changes to
containers and tensor versions, but tensors created in `torch.inference_mode()`
have no version counter. With explicit `cache=None`, THOP treats integer
`cache_idx` and `*_cache_idx` keywords as slot identifiers and ignores their
values when comparing calls. Skipping changes activation values, so use the
default full pass when tensor values or layer indices can change the work,
when using a generation cache, or when side effects matter. Do not run the
model concurrently while THOP temporarily substitutes blocks.

Skipping execution saves time. To also save weight memory, build an untied
model on `meta` and initialize only the visible modules inside
`thop.repeated.representative_blocks(model)`. This uses the same automatic
selection. If you specify a path, pass it to both the context manager and
`profile`. The remaining weights stay on `meta`.
See the [Qwen](benchmark/README.md#repeated-decoder-blocks),
[DeepSeek](benchmark/README.md#deepseek-v41-flash) and
[GLM](benchmark/README.md#glm-54) benchmarks for comparisons with full profiling.

## CLIP parameters and profiling devices

Parameter totals cover all unique registered parameters, including embeddings,
standalone projection matrices and the root logit-scale scalar. They do not
depend on whether a module has an operation-counting rule or executes a child
module's `forward`. With Chinese-CLIP 1.6.0's RN50/RBT3 configuration, THOP 0.1.3
reports 76,989,537 parameters for the full model and 38,316,896 for its visual
encoder, matching direct parameter summation. These counts were verified with
random weights on CPU, CUDA FP32 and Chinese-CLIP's mixed-FP16 conversion.

Operation totals from different profilers can differ even when parameter counts
agree. For example, `Linear(768, 768, bias=False)` on input `(4, 52, 768)` performs
`4 * 52 * 768 * 768 = 122,683,392` dense MACs, which THOP counts. In torchinfo
1.8.0, this example reports 2,359,296 mult-adds, without the sequence-length
factor. Compare individual operations and the counting conventions rather than
treating whole-model estimates from different tools as interchangeable FLOPs.

Profiling counters are held outside the model's registered buffers. You do not
need to call `model.cuda()` again after profiling: counter bookkeeping preserves
existing buffer objects, devices and values, including on exceptions. Mutations
performed by a model's own forward are not rolled back.
Temporary counter attributes inside custom hooks are compatibility values, not
model buffers, and may remain on CPU. Repeated profiling after replacing layers
works with the new shapes; place replacement layers on the intended device as
you would before an ordinary forward pass.

## Normalization counting convention

`profile` and `profile_origin` run the model in evaluation mode and restore its
previous training flags afterward. Their normalization module hooks report
**MAC-equivalents**, defined as logical scalar FLOPs divided by two. This is an
arithmetic estimate, not a count of hardware MAC instructions or fused kernels.
Each scalar add, subtract, multiply, divide and square root counts as one FLOP.

Let `N` be the number of input elements, `G` the number of independent statistics
groups, and `A` the number of affine operations present: one for `weight` and one
for `bias` (0, 1 or 2 total).

The statistics behavior follows PyTorch's [BatchNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html),
[LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)
and [InstanceNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.InstanceNorm2d.html)
definitions. The arithmetic estimates below are THOP's reporting convention.

| Statistics used during profiling | Logical FLOPs | Reported MAC-equivalents |
| --- | --- | --- |
| Stored running statistics | `(2 + A) * N` | `(2 + A) * N / 2` |
| Mean and variance computed from the input | `(5 + A) * N + 2 * G` | `(5 + A) * N / 2 + G` |
| RMSNorm with optional weight (`A` = 0 or 1) | `(3 + A) * N + 2 * G` | `(3 + A) * N / 2 + G` |

- BatchNorm and SyncBatchNorm use running statistics when available, otherwise
  input statistics with one group per channel. Running statistics treat the
  inverse standard deviation as precomputed: centering and scaling cost `2N`
  FLOPs. Affine multiplication and addition are counted separately, without
  folding them into constants or fusing the layer into a preceding convolution.
- LayerNorm always uses input statistics, including in eval mode. Each block of
  `normalized_shape` elements is one group. A two-pass reference calculation
  costs `N` FLOPs for means, `N` for centering, `2N` for biased variances, `2G`
  for epsilon addition and square root, and `N` for normalization. Centered
  values are reused for variance and normalization.
- InstanceNorm uses one group per sample and channel (also for unbatched inputs).
  Its default `track_running_stats=False` computes input statistics in eval mode;
  enabling running statistics uses the first row of the table during profiling.
- A subclass that inherits `nn.LayerNorm.forward` uses the LayerNorm module
  rule. For overrides such as GLM's FP32 indexer, ModuleHook counts the
  `F.layer_norm`, `torch.layer_norm` or `torch.native_layer_norm` calls that
  actually run. Dispatch handles both `layer_norm` and `native_layer_norm`.
- Both backends support `nn.RMSNorm`, `F.rms_norm`, `torch.rms_norm` and
  Transformers' `LlamaRMSNorm` and `GlmLoopRMSNorm`. The two Transformers
  classes normalize over the last dimension, with one group per token.
  Squaring, computing the mean and normalizing each cost `N` FLOPs. Adding
  epsilon and taking the reciprocal square root cost `2G` FLOPs. A learned
  weight adds `N` multiplications. Dispatch counts a native or fused RMSNorm
  directly. When PyTorch decomposes it, as on CPU under `no_grad()`, dispatch
  charges the same cost once at the mean inside the RMSNorm call. Unrelated
  mean-square reductions do not count as RMSNorm. A `TorchFunctionMode`
  tracks the arguments of functional RMSNorm calls. This adds Python overhead
  during profiling, including on CUDA. THOP suspends this observer inside
  standard `nn.MultiheadAttention` to preserve its native fast path.
- Only existing affine parameters contribute. For example, LayerNorm with
  `bias=False` adds the weight multiplication but no bias addition. Empty inputs
  contribute zero; small reductions can produce half-integer MAC-equivalents.

For input `(2, 3, 4)`, BatchNorm without affine reports 24 MAC-equivalents
(48 FLOPs) using running statistics. LayerNorm over the last dimension without
affine reports 66 (132 FLOPs); with both weight and bias it reports 90 (180 FLOPs).
These formulas describe the normalization contribution only: multiplying a
whole-model result by two does not guarantee a complete FLOPs count, since other
rules have their own coverage and conventions. The legacy FX and ONNX profilers
use separate counting rules.

## Testing

Install a matching PyTorch and TorchVision pair, then run
`python -m pip install ".[test]"` and `python -m pytest -q`.
TorchVision and Transformers are optional for the core package. The CPU tests
use randomly initialized models and require no network access after installation.
To benchmark selected classifiers, run
`python -m benchmark.evaluate_famous_models resnet50 vit_b_16`.
`tests/test_profile_devices.py` checks buffer registration during forward,
cleanup after errors and repeated profiling after changing layer widths. Its
CUDA FP32/FP16 cases run when CUDA is available and skip on CPU-only machines.

## Model benchmarks

Each row covers one forward pass with batch size 1 and random weights.
**Params** shows unique parameters in millions (M) or billions (B).
**Ops (G)** shows billions of [MAC-based operations](#macs-flops-and-bias-additions)
estimated by `TorchDispatchMode`.

<table>
<tr><th>CNNs</th><th>Large models</th></tr>
<tr>
<td valign="top">

| TorchVision · 224 × 224 | Params | Ops (G) |
| --- | ---: | ---: |
| AlexNet | 61.10M | 0.71 |
| VGG-11 | 132.86M | 7.61 |
| VGG-13 | 133.05M | 11.31 |
| VGG-16 | 138.36M | 15.47 |
| VGG-19 | 143.67M | 19.63 |
| ResNet-18 | 11.69M | 1.82 |
| ResNet-34 | 21.80M | 3.67 |
| ResNet-50 | 25.56M | 4.11 |
| ResNet-101 | 44.55M | 7.83 |
| ResNet-152 | 60.19M | 11.56 |
| MobileNet V2 | 3.50M | 0.31 |

</td>
<td valign="top">

| Diffusion · one step | Params | Ops (G) |
| --- | ---: | ---: |
| [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | 2.567B | 3,382.26 |
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | 0.860B | 401.92 |
| [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | 6.155B | 28,289.86 |

| Qwen · 128 tokens | Params | Ops (G) |
| --- | ---: | ---: |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 0.853B | 99.42 |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 2.213B | 243.98 |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 4.539B | 546.64 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 9.410B | 1,024.18 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 27.357B | 3,304.83 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 35.107B | 387.53 |

</td>
</tr>
</table>

<details>
<summary>Model selection and profiling settings · December 28, 2026</summary>

- **CNNs** use TorchVision 0.29.2 classifiers on CPU with FP32 inputs.
- **Diffusion** covers three distinct architectures from the top ten
  [Hugging Face Diffusers text-to-image models by downloads](https://huggingface.co/models?library=diffusers&pipeline_tag=text-to-image&sort=downloads).
  Both metrics cover only the denoiser, excluding text encoders, the VAE and
  classifier-free guidance. SDXL uses 1024 × 1024 and SD 1.5 uses 512 × 512,
  both with 77 text tokens. Z-Image-Turbo uses 1024 × 1024 and 128 text tokens.
- **Qwen** lists the latest general-purpose release at each size under 40B
  total parameters. [Qwen4-35B-A3B](https://huggingface.co/blog/qwen4) reaches
  about 56B including its n-gram embeddings. Parameters cover the full
  Transformers model, including the vision encoder. Ops cover a text-only
  forward pass with SDPA and no KV cache. The 35B mixture-of-experts model
  selects eight of its 256 routed experts per token.
- All runs used PyTorch 2.16.0. Large models ran on CUDA with Diffusers
  0.43.0 (FP32) or Transformers 5.27.1 (BF16, eager experts).

</details>

## Building and releasing

Use a full Git checkout with tags. Install the build tools with
`python -m pip install build twine`, then run `bash build.sh --build-only`
to build and check the source distribution and wheel without uploading.

- Create a stable Git tag such as `v0.1.2` on the release commit and publish
  a GitHub Release for that tag. The publish workflow checks that both
  distributions have version `0.1.2` before uploading to PyPI. Prereleases
  are skipped. The historical date-based tag is ignored.
- Between tags, setuptools-scm derives a development version from the next
  patch number, commit distance and Git hash. Before the first version tag,
  the default development version can sort below existing PyPI releases.
- Build from a Git checkout or the published sdist. The sdist preserves its
  version without Git. A plain source ZIP lacks this metadata.
- `thop.__version__` reports the installed distribution version. Reinstall
  editable checkouts after changing tags to refresh the metadata.
