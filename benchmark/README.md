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
