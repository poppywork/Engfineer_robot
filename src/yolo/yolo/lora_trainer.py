"""Single GPU trainer for Ultralytics 8.4.239."""
import torch
from torch import nn
from ultralytics.models.yolo.segment.train import SegmentationTrainer

from .lora import LoRAConv, inject


class EnergyTrainer(SegmentationTrainer):
    def __init__(self, lora, **kwargs):
        self.lora = lora
        self.checked = False
        super().__init__(**kwargs)

    def get_model(self, *args, **kwargs):
        model = super().get_model(*args, **kwargs)
        inject(model, **self.lora)
        return model

    def build_optimizer(self, model, lr, decay, **kwargs):
        # Called after Ultralytics applies its own requires_grad policy.
        head = [p for p in model.model[-1].parameters() if p.requires_grad]
        adapters = [p for m in model.modules() if isinstance(m, LoRAConv)
                    for p in (m.down.weight, m.up.weight)]
        model.requires_grad_(False)
        for p in adapters + head:
            p.requires_grad_(True)
        self.freeze_layer_names = [f'model.{i}.' for i in range(len(model.model)-1)]
        self.probes = [adapters[1], head[0], model.model[0].conv.weight]
        self.initial = [p.detach().clone() for p in self.probes]
        sizes = [sum(p.numel() for p in group) for group in (adapters, head, model.parameters())]
        print('Parameters: adapter=%d head=%d total=%d' % tuple(sizes), flush=True)
        return torch.optim.AdamW([
            dict(params=adapters, lr=lr),
            dict(params=[p for p in head if p.ndim > 1], lr=self.lora['head_lr']),
            dict(params=[p for p in head if p.ndim == 1], lr=self.lora['head_lr'], weight_decay=0.)
        ], weight_decay=decay)

    def optimizer_step(self):
        if not self.checked:
            assert all(p.grad is None for p in self.model.parameters() if not p.requires_grad)
            assert not any(m.training for b in list(self.model.model)[:-1]
                           for m in b.modules() if isinstance(m, nn.BatchNorm2d))
        scale = self.scaler.get_scale() if not self.checked else None
        super().optimizer_step()
        if not self.checked:
            changes = [(p.detach() - old).abs().max().item() for p, old in zip(self.probes, self.initial)]
            print("AMP scale", scale, "->", self.scaler.get_scale(), "probe deltas", changes, flush=True)
            if changes[2] != 0:
                raise RuntimeError('Frozen backbone updated')
            if min(changes[:2]) > 0:
                print('Verified LoRA, head and frozen parameter deltas:', changes, flush=True)
                self.checked = True

    def validate(self):
        if not self.checked:
            raise RuntimeError('No verified optimizer update')
        metrics = self.validator(self)
        metrics.pop('fitness', None)
        fitness = float(metrics['metrics/mAP50-95(M)'])
        self.best_fitness = max(self.best_fitness or 0., fitness)
        print(f'Mask mAP50-95={fitness:.5f} peak allocated={torch.cuda.max_memory_allocated()/2**20:.0f} MiB', flush=True)
        return metrics, fitness

    def final_eval(self):
        # Evaluate the merged standard model in a fresh process, without trainer GPU state.
        print(f'Best mask checkpoint: {self.best}', flush=True)
