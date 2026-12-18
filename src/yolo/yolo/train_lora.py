"""Train only adapters and Segment26. Launch from the package root."""
import argparse
from pathlib import Path

import yaml

from .lora_trainer import EnergyTrainer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / 'config/train_lora.yaml').read_text())
    opts = config['train']
    opts.update(model=str(ROOT / 'models/yolo26x-seg.pt'),
                data=str(ROOT / 'datasets/energy_dataset/data.yaml'),
                project=str(ROOT / 'runs'), name='energy_smoke' if args.smoke else 'energy_lora')
    if args.smoke:
        opts.update(epochs=2, fraction=48, plots=False, workers=2)
    target = ROOT / 'runs' / opts['name']
    if target.exists():
        raise FileExistsError(f'Please archive {target} before starting a new run')
    trainer = EnergyTrainer(lora=config['lora'], overrides=opts)
    (trainer.save_dir / 'lora.yaml').write_text(yaml.safe_dump(config['lora']))
    trainer.train()


if __name__ == '__main__':
    main()
