"""Observation choices, independent binary labels. No command API."""
from pathlib import Path
import csv
import json
import numpy as np


def write(path, rows):
    with Path(path).open('w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def quality(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    assert len(y) and y.shape == p.shape and np.isin(y,[0,1]).all()
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    multiple = len(np.unique(y)) > 1
    bins = np.minimum((10*p).astype(int), 9)
    ece = sum(abs((y[bins == i]-p[bins == i]).sum()) for i in range(10))/len(p)
    return dict(n=len(y), positives=int(y.sum()), roc=roc_auc_score(y,p) if multiple else None,
                ap=average_precision_score(y,p) if multiple else None,
                brier=float(np.mean((y-p)**2)), ece=float(ece))


def comparison(y, order, reference):
    y, order = np.asarray(y, int), np.asarray(order, int)
    assert y.shape == order.shape and (np.sort(order,axis=1)==np.arange(y.shape[1])).all()
    hit = np.take_along_axis(y, order, axis=1)
    gain = int(((hit[:,0]==1)&(reference==0)).sum())
    lost = int(((hit[:,0]==0)&(reference==1)).sum())
    return dict(scenes=len(y), gain=gain, loss=lost, upper=int(y.max(1).sum()),
                gap=int(y.max(1).sum()-hit[:,0].sum()),
                **{f'top{k}':int(hit[:,:k].max(1).sum()) for k in (1,2,3)})


def tables(y, p, model, names, label='both'):
    return [dict(model=model,label=label,action=name,**quality(y[:,j],p[:,j]))
            for j,name in enumerate(names)] + [dict(model=model,label=label,action='all',**quality(y,p))]
