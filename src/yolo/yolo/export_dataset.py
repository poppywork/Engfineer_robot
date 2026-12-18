"""Export only energy polygons. Existing exports are never overwritten."""
import csv
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from shapely import make_valid
from shapely.geometry import Polygon

from .augment_dataset import augment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets'
OUT = DATA / 'energy_dataset'
CFG = yaml.safe_load((ROOT / 'config/augmentation.yaml').read_text())


def export(item):
    index, path = item
    label = path.with_suffix('.json')
    if not label.exists():
        return []
    shapes = [s for s in json.loads(label.read_text())['shapes'] if s['shape_type'] == 'polygon']
    if not shapes:
        return []
    if len(shapes) != 1 or shapes[0]['label'] != 'energy':
        raise ValueError(path)
    poly = Polygon(shapes[0]['points'])
    if not poly.is_valid:
        repaired = make_valid(poly)
        poly = max(repaired.geoms, key=lambda g: g.area)
        if poly.area < .999 * repaired.area or poly.interiors:
            raise ValueError(path)
    image = cv2.imread(str(path))
    h, w = image.shape[:2]
    rng = np.random.default_rng([CFG['seed'], index])
    rows = []
    splits = ['val', 'robustness'] if index in CFG['validation'] else ['train']
    for split in splits:
        for op in CFG.get(split, ['original']):
            im, region = augment(image, poly, op, rng, CFG)
            stem = f'{path.stem}_{op}'
            dest = OUT / 'images' / split / stem
            if op == 'original':
                dest = dest.with_suffix('.png')
                shutil.copyfile(path, dest)
            else:
                dest = dest.with_suffix('.jpg')
                if not cv2.imwrite(str(dest), im, [cv2.IMWRITE_JPEG_QUALITY, CFG['jpeg_quality']]):
                    raise IOError(dest)
            pts = np.asarray(region.exterior.coords)[:-1] / [w, h]
            text = '0 ' + ' '.join(f'{n:.9f}' for n in pts.flat) + '\n'
            (OUT / 'labels' / split / (stem + '.txt')).write_text(text)
            rows.append((index, path.name, split, dest.name, op))
    return rows


def main():
    cv2.setNumThreads(1)
    OUT.mkdir()
    for split in ('train', 'val', 'robustness'):
        for folder in ('images', 'labels'):
            (OUT / folder / split).mkdir(parents=True)
    files = sorted((DATA / 'raw').glob('*.png'))
    with ThreadPoolExecutor(5) as pool, (OUT / 'manifest.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'source', 'split', 'image', 'operation'])
        for rows in pool.map(export, enumerate(files, 1)):
            writer.writerows(rows)
    (OUT / 'classes.txt').write_text('energy\n')
    (OUT / 'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/robustness\nnames:\n  0: energy\n')


if __name__ == '__main__':
    main()
