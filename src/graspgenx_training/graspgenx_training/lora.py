"""Small, dependency-free LoRA helpers for discriminator fine-tuning.

The deployment model does not need to know about these wrappers.  Training
injects them after loading the parent checkpoint, then merges them back into
ordinary ``nn.Linear`` modules before exporting the deployable checkpoint.
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """A linear layer with a trainable low-rank residual."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear can wrap only nn.Linear")
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        if alpha <= 0:
            raise ValueError("LoRA alpha must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("LoRA dropout must be in [0, 1)")

        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        self.merged = False

        dtype = base_layer.weight.dtype
        device = base_layer.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base_layer.in_features, dtype=dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.empty(base_layer.out_features, self.rank, dtype=dtype, device=device)
        )
        self.reset_lora_parameters()

    @property
    def in_features(self):
        return self.base_layer.in_features

    @property
    def out_features(self):
        return self.base_layer.out_features

    @property
    def bias(self):
        return self.base_layer.bias

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta_weight(self):
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, inputs):
        output = self.base_layer(inputs)
        if not self.merged:
            update = F.linear(self.dropout(inputs), self.lora_A)
            update = F.linear(update, self.lora_B)
            output = output + update * self.scaling
        return output

    @torch.no_grad()
    def merge(self):
        """Merge the adapter into the base layer in place."""
        if not self.merged:
            self.base_layer.weight.add_(
                self.delta_weight().to(
                    device=self.base_layer.weight.device,
                    dtype=self.base_layer.weight.dtype,
                )
            )
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """Undo a previous merge, useful for debugging or another export."""
        if self.merged:
            self.base_layer.weight.sub_(
                self.delta_weight().to(
                    device=self.base_layer.weight.device,
                    dtype=self.base_layer.weight.dtype,
                )
            )
            self.merged = False


def _parent_and_child(root: nn.Module, qualified_name: str):
    parts = qualified_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora(
    model: nn.Module,
    target_pattern: str,
    rank: int,
    alpha: float,
    dropout: float,
):
    """Replace matching Linear modules and return their qualified names."""
    pattern = re.compile(target_pattern)
    targets = [
        (name, module)
        for name, module in list(model.named_modules())
        if name and isinstance(module, nn.Linear) and pattern.fullmatch(name)
    ]
    if not targets:
        raise ValueError(f"No Linear modules matched LoRA target pattern: {target_pattern}")

    injected = []
    for name, module in targets:
        parent, child = _parent_and_child(model, name)
        setattr(parent, child, LoRALinear(module, rank, alpha, dropout))
        injected.append(name)
    return injected


def iter_lora_modules(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def prepare_lora_training(
    model: nn.Module,
    trainable_prefixes=(
        "sample_encoder",
        "gripper_encoder",
        "gripper_backbone_3dconv",
        "gripper_backbone_2dconv",
        "gripper_backbone_mlp",
        "prediction_head",
    ),
):
    """Freeze the base model and enable adapters plus small task branches."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    adapter_count = 0
    for _, module in iter_lora_modules(model):
        module.lora_A.requires_grad = True
        module.lora_B.requires_grad = True
        adapter_count += module.lora_A.numel() + module.lora_B.numel()

    for name, parameter in model.named_parameters():
        if any(
            name == prefix or name.startswith(prefix + ".")
            for prefix in trainable_prefixes
        ):
            parameter.requires_grad = True

    return adapter_count


def parameter_counts(model: nn.Module):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return dict(total=int(total), trainable=int(trainable))


def adapter_state_dict(model: nn.Module):
    """Return CPU-only adapter weights suitable for a small sidecar file."""
    state = OrderedDict()
    for name, module in iter_lora_modules(model):
        state[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
        state[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
    if not state:
        raise ValueError("Model does not contain any LoRA modules")
    return state


@torch.no_grad()
def merge_lora_modules(model: nn.Module):
    """Merge adapters and restore the original Linear module structure."""
    targets = list(iter_lora_modules(model))
    for name, module in targets:
        module.merge()
        parent, child = _parent_and_child(model, name)
        setattr(parent, child, module.base_layer)
    return [name for name, _ in targets]
