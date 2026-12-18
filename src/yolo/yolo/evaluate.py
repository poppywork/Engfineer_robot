"""Evaluate real and transformed validation images separately."""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run = ROOT / 'runs' / ('energy_smoke' if args.smoke else 'energy_lora')
    model = YOLO((run if args.smoke else ROOT / 'models') / 'energy_best.pt')
    for split in (['val'] if args.smoke else ['val', 'test']):
        scores = model.val(data=str(ROOT / 'datasets/energy_dataset/data.yaml'),
                           split=split, imgsz=640, batch=2, workers=2, device=0,
                           project=str(run), name='real' if split == 'val' else 'robustness',
                           plots=not args.smoke)
        (run / f'{split}.json').write_text(json.dumps(scores.results_dict, indent=2, default=float))


if __name__ == '__main__':
    main()
