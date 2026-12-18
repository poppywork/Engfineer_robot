"""Merge the locally trained EMA checkpoint and check raw outputs before postprocessing."""
import argparse
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO

from .lora import LoRAConv, merge_all

ROOT = Path(__file__).resolve().parents[1]


def outputs(model, x):
    (detections, proto), raw = model(x)
    result = [proto]
    for branch in ('one2many', 'one2one'):
        for key in ('scores', 'boxes', 'mask_coefficient'):
            result.append(raw[branch][key])
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run = ROOT / 'runs' / ('energy_smoke' if args.smoke else 'energy_lora')
    dest = run if args.smoke else ROOT / 'models'
    ckpt = torch.load(run / 'weights/best.pt', map_location='cpu', weights_only=False)
    model = ckpt['ema'].float().eval()
    layers = [n for n, m in model.named_modules() if isinstance(m, LoRAConv)]
    assert layers
    head = f'model.{len(model.model)-1}.'
    state = {k: v for k, v in model.state_dict().items()
             if k.startswith(head) or any(k in (f'{n}.down.weight', f'{n}.up.weight') for n in layers)}
    torch.save(dict(weights=state, config=yaml.safe_load((run / 'lora.yaml').read_text()),
                    names=model.names, base='yolo26x-seg.pt'), dest / 'energy_adapter.pt')
    sample = next((ROOT / 'datasets/energy_dataset/images/val').glob('*.png'))
    rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(sample)), (640, 384)), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255)
    before = outputs(model, x)
    merge_all(model)
    assert not any(isinstance(m, LoRAConv) for m in model.modules())
    temp = dest / 'energy_pending.pt'
    torch.save(dict(model=model, train_args=ckpt['train_args'], version=ckpt['version']), temp)
    merged = YOLO(temp, task='segment').model.eval()
    after = outputs(merged, x)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, atol=0.002, rtol=0.0005)
    print('Maximum merge error:', max((a-b).abs().max().item() for a,b in zip(before,after)))
    temp.replace(dest / 'energy_best.pt')


if __name__ == '__main__':
    main()
