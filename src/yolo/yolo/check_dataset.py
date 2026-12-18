"""Validate exported polygons, render contact sheets and package the dataset."""
import csv
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics.data.utils import check_det_dataset, verify_image_label

from .export_dataset import OUT, DATA


def check(row):
    split = row['split']
    path = OUT / 'images' / split / row['image']
    label = OUT / 'labels' / split / (path.stem + '.txt')
    result = verify_image_label((str(path), str(label), '', False, 1, 0, 0, False))
    assert result[0] and len(result[3]) == 1 and not result[-1], (path, result[-1])
    coords = result[3][0]
    assert label.read_text().startswith('0 ') and np.all((coords >= 0) & (coords <= 1))
    poly = Polygon(coords)
    assert poly.is_valid and poly.area > 0, path
    image = cv2.imread(str(path))
    assert image.shape == (1080, 1920, 3)
    if row['operation'] == 'original':
        assert (DATA / 'raw' / row['source']).read_bytes() == path.read_bytes()
    tile = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    points = np.rint(coords * [320, 180]).astype(np.int32)
    overlay = tile.copy()
    cv2.fillPoly(overlay, [points], (50, 230, 90))
    cv2.addWeighted(overlay, .32, tile, .68, 0, tile)
    cv2.polylines(tile, [points], True, (40, 255, 120), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (0, 0), (165, 19), (30, 30, 30), -1)
    cv2.putText(tile, row['index'] + ' ' + row['operation'], (4, 14), 0, .45, (255,)*3, 1, cv2.LINE_AA)
    return tile


def main():
    cv2.setNumThreads(1)
    meta = check_det_dataset(str(OUT / 'data.yaml'), autodownload=False)
    print(meta['train'], meta['val'], meta['test'])
    preview = DATA / 'preview'
    preview.mkdir(exist_ok=True)
    with (OUT / 'manifest.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    samples = {}
    for split, count, repeats in [('train', 720, 20), ('val', 12, 1), ('robustness', 120, 10)]:
        items = [row for row in rows if row['split'] == split]
        groups[split] = {row['source'] for row in items}
        assert len(items) == len(set(r['image'] for r in items)) == count
        assert len(list((OUT / 'labels' / split).glob('*.txt'))) == count
        assert len(list((OUT / 'images' / split).iterdir())) == count
        assert all(sum(r['source'] == s for r in items) == repeats for s in groups[split])
        with ThreadPoolExecutor(5) as pool:
            tiles = list(pool.map(check, items))
        for i in range(0, count, 20):
            batch = tiles[i:i+20]
            sheet = np.vstack([np.hstack(batch[j:j+4]) for j in range(0, len(batch), 4)])
            assert cv2.imwrite(str(preview / f'{split}_{i//20+1:02d}.jpg'), sheet)
        samples[split] = tiles
        print(split, len(groups[split]), count, 'OK', flush=True)
    assert not groups['train'] & groups['val'] and groups['val'] == groups['robustness']
    originals = samples['train'][::20] + samples['val']
    sheet = np.vstack([np.hstack(originals[i:i+6]) for i in range(0, 48, 6)])
    assert cv2.imwrite(str(preview / 'originals.jpg'), sheet)
    archive = DATA / 'energy_dataset.zip'
    with zipfile.ZipFile(archive, 'x') as z:
        for file in sorted(OUT.rglob('*')):
            if file.is_file() and file.suffix != '.cache':
                z.write(file, file.relative_to(DATA))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == 1707
    print('ZIP OK')


if __name__ == '__main__':
    main()
