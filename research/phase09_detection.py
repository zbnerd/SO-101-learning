"""RGB-only inference utilities and independent, one-to-one detection evaluation."""
import numpy as np
from scipy import ndimage

NAMES = ("cube", "bin")
NORMAL = ("single", "pair", "novel")
OVERLAPS = np.arange(50, 100, 5)/100


def iou(a, b):
    # Half-open edges, a single box against N others.
    wh = (np.minimum(a[2:], b[:, 2:])-np.maximum(a[:2], b[:, :2])).clip(min=0)
    common = wh.prod(axis=1)
    union = np.prod(a[2:]-a[:2]) + (b[:, 2:]-b[:, :2]).prod(axis=1) - common
    return common/np.maximum(union, 1e-12)


def nms(proposals, threshold=.45):
    keep = []
    for cls in range(2):
        boxes = proposals[proposals[:, 5] == cls]
        boxes = boxes[np.argsort(-boxes[:, 4], kind="stable")]
        while len(boxes) and len(keep) < 40:
            keep.append(boxes[0])
            boxes = boxes[1:][iou(boxes[0, :4], boxes[1:, :4]) <= threshold]
    return np.array(keep, dtype=float).reshape(-1, 6)


def rgb_boxes(rgb):
    """Original 9c orange decision, extended with a separate green bin component."""
    import phase09_hover as h
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    masks = ((r>95) & (r>1.34*g) & (g>1.16*b) & (r-b>65) & (r>1.65*b),
             (g>80) & (g>1.08*b) & (g>1.3*r))
    out = []
    for c, mask in enumerate(masks):
        if c == 0:
            n, uv, ambiguous = h.center(rgb)
            if ambiguous or not 7 <= n <= 22:
                continue
            xy = h.project(uv, h.Z+.014)
            if not (.145 < np.linalg.norm(xy) < .305 and xy[0] > .04):
                continue
        labels, num = ndimage.label(mask, np.ones((3, 3)))
        if num:
            y, x = np.nonzero(labels == np.bincount(labels.ravel())[1:].argmax()+1)
            if c == 0 or len(x) >= 150:
                out.append([x.min(), y.min(), x.max()+1, y.max()+1, 1., c])
    return np.array(out, dtype=float).reshape(-1, 6)


def matches(rows, predictions, cls):
    """Greedy matching for each IoU separately. Equal scores share a PR point."""
    events, total = [], 0
    for row, pred in zip(rows, predictions, strict=True):
        targets = np.array([o["box"] for o in row["gt"] if o["cls"] == cls]).reshape(-1, 4)
        total += len(targets)
        used = np.zeros((len(OVERLAPS), len(targets)), dtype=bool)
        for box in sorted(pred[pred[:, 5] == cls], key=lambda b: -b[4]):
            hit = np.zeros(len(OVERLAPS), dtype=bool)
            if len(targets):
                overlaps = np.where(used, -1., iou(box[:4], targets))
                j = overlaps.argmax(axis=1)
                hit = overlaps.max(axis=1) >= OVERLAPS
                used[hit, j[hit]] = True
            events.append([box[4], *hit])
    data = np.array(events).reshape(-1, len(OVERLAPS)+1)
    return total, data[np.argsort(-data[:, 0], kind="stable")]


def scores(matched, conf):
    total, data = matched
    n = int((data[:, 0] >= conf).sum())
    tp = int(data[:n, 1].sum())
    p = tp/n if n else 0.
    r = tp/total if total else 0.
    ap = np.zeros(len(OVERLAPS))
    if total and len(data):
        end = np.flatnonzero(np.r_[data[:-1, 0] != data[1:, 0], True])
        correct = data[:, 1:].cumsum(axis=0)[end]
        recall = correct/total
        prec = correct/(end[:, None]+1)
        for k in range(len(OVERLAPS)):
            envelope = np.maximum.accumulate(prec[::-1, k])[::-1]
            idx = np.searchsorted(recall[:, k], np.arange(101)/100)
            ap[k] = np.r_[envelope, 0][idx].mean()
    return dict(gt=total, tp=tp, fp=n-tp, fn=total-tp, precision=p, recall=r,
                f1=2*tp/max(total+n, 1), ap50=ap[0] if total else None,
                ap50_95=ap.mean() if total else None)


def summary(rows, preds, cutoffs, subset=None):
    selected = [(row, p) for row, p in zip(rows, preds, strict=True)
                if subset is None or row["kind"] in subset]
    rows, preds = zip(*selected)
    return {name: scores(matches(rows, preds, cls), cutoffs[cls]) for cls, name in enumerate(NAMES)}


def detection_pass(normal):
    return all(normal[name][k] >= .90 for name in NAMES for k in ("precision", "recall", "ap50"))


def choose(boxes, cutoffs, need_bin):
    """Conservative RGB-only permission. Never given scene kind, seed, labels or geometry."""
    cubes, bins = [boxes[(boxes[:, 5] == c) & (boxes[:, 4] >= t)] for c, t in enumerate(cutoffs)]
    if len(cubes) != 1 or len(bins) != int(need_bin):
        return None
    # Reject the arm's projected corridor and tiny, partially visible boxes.
    x1, y1, x2, y2 = cubes[0, :4]
    if abs((x1+x2)/2-64) < 7 or min(x2-x1, y2-y1) < 2.5:
        return None
    return cubes[0, :4]
