"""Predict a one-second trajectory on CPU from synchronized local arrays. Offline only."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from phase110_clips import checked, reduce_rgb
from phase110_rgbpath import predict, SEEDS


def cameras(x):
    if x.dtype != np.uint8 or not len(x):
        raise ValueError('Expected nonempty uint8 RGB observations')
    if x.shape[1:] == (2, 96, 128, 3):
        x = np.stack([reduce_rgb(pair) for pair in x])
    if x.shape[1:] != (2, 3, 24, 32):
        raise ValueError('Expected overhead and wrist RGB of size 96x128 HWC or 24x32 CHW')
    if not x.any(axis=(2, 3, 4)).all():
        raise ValueError('Empty camera view')
    return x


def run(root, q, rgb, manifest):
    if q.shape != (len(rgb), 6, 6) or not np.isfinite(q).all():
        raise ValueError('Expected six finite joint observations per image pair')
    frames = cameras(rgb)
    with manifest.open(encoding='utf-8') as f:
        files = [v for v in csv.DictReader(f) if v['method'] == 'rgb' and float(v['size']) == 1]
    if sorted(int(v['seed']) for v in files) != sorted(SEEDS):
        raise ValueError('Incomplete ensemble')
    predictions = []
    for row in files:
        path = checked(root / row['name'], row['sha256'])
        predictions.append(predict(path, q, frames))
    out = np.mean(predictions, axis=0)
    if not np.isfinite(out).all():
        raise ValueError('Invalid prediction')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('observations', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--models', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.observations, allow_pickle=False) as data:
        result = run(args.models, data['q'], data['rgb'], args.models/'rgb_checkpoints.csv')
    with args.output.open('xb') as dest:
        np.savez(dest, predicted=result)
    print(result.shape, 'offline command estimates in dataset units')
