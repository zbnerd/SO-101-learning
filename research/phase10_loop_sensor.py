"""10.2. Frozen one-class destination proposal. No access to the plant or teacher."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np

THRESHOLD = .25
SIZE = (128, 96)


def frozen(config):
    import torch
    from phase10_rpl_bin import model, hashfile
    path, = Path("/kaggle/input").rglob("rpl_whole_mix/final.pt")
    assert hashfile(path) == config["weight"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["step"] == 74160 and ck["epoch"] == 1
    assert sha256(json.dumps(ck["config"], sort_keys=True).encode()).hexdigest() == config["signature"]
    net = model()
    net.load_state_dict(ck["net"], strict=True)
    return net.requires_grad_(False).eval()


def predict(net, rgb):
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import process_mask
    start = perf_counter()
    small = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)
    with torch.inference_mode():
        x = torch.from_numpy(small).permute(2, 0, 1)[None].float()/255
        out, (_, _, proto) = net(F.interpolate(x, (384, 512), mode="bilinear", align_corners=False))
        det, = non_max_suppression(out.float().clone(), .01, .7, nc=1, max_det=50, max_time_img=3.)
        n = int((det[:, 4] >= THRESHOLD).sum())
        mask = np.zeros(SIZE[::-1], bool)
        box = None
        if n:
            masks = process_mask(proto[0].float(), det[:1, 6:], det[:1, :4], (384, 512), upsample=True)
            mask = F.interpolate(masks[:, None].float(), SIZE[::-1], mode="nearest")[0, 0].bool().numpy()
            box = (det[0, :4]/4).tolist()
        details = dict(conf=float(det[0, 4]) if len(det) else 0., detections=n,
                       box=json.dumps(box), pred_px=int(mask.sum()), rgb_sha=sha256(small).hexdigest(),
                       net_ms=(perf_counter()-start)*1000)
    return mask, details


def propose(foreground, mask):
    """Only select rim evidence. Never crop the wall, floor or occlusion safety tests."""
    # One low-resolution pixel of registration tolerance at the boundary.
    band = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    return foreground & cv2.resize(band, foreground.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def destination(bins, fit, packet, mask, count, width):
    # Fit the independent RGB proposal first, even if the conventional detector finds nothing.
    candidate = None
    reason = "rgb_missing" if not count else "ambiguous"
    if count == 1 and mask.any():
        with patch.object(bins.cam.policy.ins, "components", lambda fg: [propose(fg, mask)]):
            candidate, reason = fit(packet, width)
    # Keep the complete scene for vetoes. No fallback, including after a missed detection.
    other, guard = fit(packet, width)
    if guard in {"ambiguous", "occupied", "blocked_view", "occluded", "unobserved"}:
        return None, guard, guard, reason
    if candidate is None or reason != "clear":
        return candidate, reason, guard, reason
    if other is not None and (not bins.consistent(other, candidate) or
                              np.linalg.norm(other.center-candidate.center) > .004):
        return None, "disagreement", guard, reason
    return candidate, reason, guard, reason
