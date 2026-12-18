"""Deterministic image and polygon transformations for one instance."""
import cv2
import numpy as np
from shapely.geometry import Polygon, box


def geometry(image, poly, op, rng, cfg):
    h, w = image.shape[:2]
    center = ((w - 1) / 2, (h - 1) / 2)
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    for _ in range(100):
        matrix = np.eye(3)
        if op.startswith('rotate'):
            angle = rng.uniform(5, cfg['rotation'])
            matrix[:2] = cv2.getRotationMatrix2D(center, angle if op.endswith('left') else -angle, 1)
        elif op in ('smaller', 'larger'):
            scale = rng.uniform(.8, .95) if op == 'smaller' else rng.uniform(1.05, 1.2)
            matrix[:2] = cv2.getRotationMatrix2D(center, 0, scale)
        elif op == 'flip':
            matrix[0] = [-1, 0, w-1]
        elif op == 'shift':
            matrix[:2, 2] = rng.uniform(-1, 1, 2) * [w, h] * cfg['translation']
        elif op.startswith('perspective'):
            delta = rng.uniform(-1, 1, (4, 2)) * [w, h] * cfg['perspective']
            matrix = cv2.getPerspectiveTransform(corners, np.float32(corners + delta))
        else:
            raise ValueError(op)
        points = np.asarray(poly.exterior.coords)[:-1]
        full = Polygon(cv2.perspectiveTransform(points[None], matrix)[0])
        clipped = full.intersection(box(0, 0, w-1, h-1))
        if (clipped.geom_type == 'Polygon' and clipped.area >= cfg['min_visible'] * full.area
                and not clipped.interiors and clipped.is_valid):
            return cv2.warpPerspective(image, matrix, (w, h), borderValue=(114,)*3), clipped
    raise ValueError(f'Cannot safely transform {op}')


def augment(image, poly, op, rng, cfg):
    if op in ('mixed_a', 'mixed_b'):
        chain = ('rotate_left', 'bright', 'noise') if op == 'mixed_a' else ('perspective_b', 'smaller', 'motion')
        for step in chain:
            image, poly = augment(image, poly, step, rng, cfg)
        return image, poly
    h, w = image.shape[:2]
    x = np.arange(256, dtype=float)
    if op == 'original':
        return image, poly
    if op in ('bright', 'dark', 'contrast', 'gamma'):
        if op == 'contrast':
            y = (x - 128) * rng.choice([.75, 1.25]) + 128
        elif op == 'gamma':
            y = 255 * (x / 255) ** rng.choice([.75, 1.35])
        else:
            y = x * (1 + rng.uniform(.12, .30) * (1 if op == 'bright' else -1))
        image = cv2.LUT(image, np.clip(y, 0, 255).astype('uint8'))
    elif op == 'hsv':
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + rng.choice([-5, 5])) % 180
        hsv[:, :, 1] = cv2.LUT(hsv[:, :, 1], np.minimum(x * rng.uniform(.8, 1.2), 255).astype('uint8'))
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    elif op == 'shadow':
        yy, xx = np.ogrid[:h, :w]
        line = xx / w + rng.uniform(-.6, .6) * (yy / h - .5) - rng.uniform(.3, .7)
        ratio = 1 - rng.uniform(.25, .5) * np.clip(0.5 + 8 * line, 0, 1)
        image = (image * ratio[:, :, None]).astype('uint8')
    elif op == 'noise':
        noise = rng.standard_normal(image.shape, dtype=np.float32) * rng.uniform(5, 15)
        image = np.clip(image + noise, 0, 255).astype('uint8')
    elif op == 'blur':
        k = int(rng.choice([3, 5]))
        image = cv2.GaussianBlur(image, (k, k), 0)
    elif op == 'motion':
        k = int(rng.choice([3, 5, 7, 9]))
        kernel = np.zeros((k, k), np.float32)
        kernel[k//2] = 1/k
        image = cv2.filter2D(image, -1, kernel if rng.random() < .5 else kernel.T)
    else:
        return geometry(image, poly, op, rng, cfg)
    return image, poly
