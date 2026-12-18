"""Low-rank residual for pointwise, ungrouped, stride-one convolutions."""
import torch
from torch import nn


class LoRAConv(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.dropout = nn.Dropout(dropout)
        self.down = nn.Conv2d(base.in_channels, rank, 1, bias=False)
        self.up = nn.Conv2d(rank, base.out_channels, 1, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.up(self.down(self.dropout(x))) * self.scale

    @torch.no_grad()
    def merge(self):
        delta = self.up.weight.flatten(1) @ self.down.weight.flatten(1)
        self.base.weight.add_(delta[:, :, None, None], alpha=self.scale)
        return self.base


def inject(model, layers, rank, alpha, dropout, **_):
    assert type(model.model[-1]).__name__ == 'Segment26'
    count = 0
    for i in layers:
        block = model.model[i]
        targets = [(name, m) for name, m in block.named_modules()
                   if isinstance(m, nn.Conv2d) and m.kernel_size == m.stride == (1, 1)
                   and m.groups == 1 and m.padding == (0, 0)]
        if not targets:
            raise ValueError(f'No pointwise convolutions in layer {i}')
        for name, conv in targets:
            parent, _, key = name.rpartition('.')
            setattr(block.get_submodule(parent), key, LoRAConv(conv, rank, alpha, dropout))
            count += 1
    print(f'Injected {count} LoRA convolutions', flush=True)


def merge_all(model):
    for name, layer in list(model.named_modules()):
        if isinstance(layer, LoRAConv):
            parent, _, key = name.rpartition('.')
            setattr(model.get_submodule(parent), key, layer.merge())
