"""Compare both THOP counters on identical, randomly initialized models."""

import argparse

import torch
from torchvision import models
from transformers import BertConfig, BertModel, LlamaConfig, LlamaForCausalLM

from thop import profile


def direct_macs(macs, layers, path="model"):
    """Remove child totals before comparing where work was attributed."""
    yield path, macs - sum(row[0] for row in layers.values())
    for name, (child_macs, _, children) in layers.items():
        yield from direct_macs(child_macs, children, f"{path}.{name}")


def compare(name, model, inputs):
    model.eval()
    results = []
    for backend in ("ModuleHook", "TorchDispatchMode"):
        macs, params, layers = profile(
            model, inputs, backend=backend, verbose=False, ret_layer_info=True
        )
        results.append((macs, params, dict(direct_macs(macs, layers))))
    (hook, hp, left), (dispatch, dp, right) = results
    print(f"{name} | {hook:,} | {dispatch:,} | {dispatch - hook:+,} | {hp:,} | {dp:,}", flush=True)
    for path in sorted(left.keys() | right.keys()):
        delta = right.get(path, 0) - left.get(path, 0)
        if delta:
            print(f"  {path}  {delta:+,} MAC-based ops")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.manual_seed(0)
    print("Model | Hook MAC-based ops | Dispatch MAC-based ops | Delta | Hook params | Dispatch params")
    print("---|---:|---:|---:|---:|---:")
    with torch.device(args.device):
        image = torch.randn(1, 3, 224, 224)
        tokens = torch.ones(1, 128, dtype=torch.long)
        inputs = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
        compare("ResNet-50", models.resnet50(weights=None), (image,))
        compare("ViT-B/16", models.vit_b_16(weights=None), (image,))
        compare("BERT-base", BertModel(BertConfig(attn_implementation="sdpa")), inputs)
        config = LlamaConfig(use_cache=False, attn_implementation="sdpa")
        compare("Llama-7B", LlamaForCausalLM(config), inputs)
