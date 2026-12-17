"""Kaggle CPU. Two-scale anchor-based YOLO for two small synthetic classes.

Custom PyTorch implementation, YOLOv3 objectness/classes and YOLOv5 box decode.
The frozen 9c controller and the older policy networks are not trained here.
"""
import copy
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import phase09_detection as det
import phase09_detection_scenes as scenes
from phase09_hover import INPUT, OUT, digest, write

SEED = 91517
STRIDES = (4, 8)
ANCHORS = (4., 27.)
BATCH = 32
EPOCHS = 24


def load(split):
    path, = INPUT.rglob(f"boxes_{split}.npz")
    manifest = json.loads(path.with_name("scenes.json").read_text())
    assert manifest["source"] == digest(Path(scenes.__file__))
    meta = manifest["labels"][split]
    assert digest(path) == meta["sha256"]
    with np.load(path, allow_pickle=False) as archive:
        rgb, rows = archive["rgb"], json.loads(str(archive["annotations"]))
    assert rgb.dtype == np.uint8 and rgb.shape == (meta["images"], 96, 128, 3)
    assert len(rows) == len(rgb) == len(set(r["seed"] for r in rows))
    assert meta["boxes"] == [sum(t["cls"] == c for r in rows for t in r["gt"]) for c in range(2)]
    print(split, "bytes", path.stat().st_size, "rgb", rgb.shape, "boxes", meta["boxes"], flush=True)
    return rgb, rows


def conv(ch_in, ch_out, stride=1):
    return nn.Sequential(nn.Conv2d(ch_in, ch_out, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(ch_out), nn.SiLU())


class GridYOLO(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep even the sub-stride pixels of the 3-5 pixel cubes.
        self.fine = nn.Sequential(nn.PixelUnshuffle(2), conv(12, 16, 2), conv(16, 24), conv(24, 24))
        self.coarse = nn.Sequential(conv(24, 32, 2), conv(32, 32), conv(32, 32))
        self.heads = nn.ModuleList(nn.Conv2d(c, 7, 1) for c in (24, 32))
        for head in self.heads:
            nn.init.constant_(head.bias[4], -4.)

    def forward(self, rgb):
        x = self.fine(rgb.permute(0, 3, 1, 2).float()/255.)
        return [self.heads[0](x), self.heads[1](self.coarse(x))]


def encode(rows):
    targets = [torch.zeros(len(rows), 7, 96//s, 128//s) for s in STRIDES]
    for n, row in enumerate(rows):
        for obj in row["gt"]:
            x, y, r, b = obj["box"]
            k = int(max(r-x, b-y) > 10)
            s, a = STRIDES[k], ANCHORS[k]
            u, v = (x+r)/(2*s), (y+b)/(2*s)
            for j in range(int(v)-1, int(v)+2):
                for i in range(int(u)-1, int(u)+2):
                    if max(abs(u-i-.5), abs(v-j-.5)) > .8:
                        continue
                    t = targets[k][n, :, j, i]
                    assert t[4] == 0
                    t[:5] = torch.tensor([u-i, v-j, (r-x)/a, (b-y)/a, 1.])
                    t[5+obj["cls"]] = 1.
    return targets


def decode_offsets(box):
    p = 2*torch.sigmoid(box)
    return torch.cat((p[..., :2]-.5, p[..., 2:]**2), dim=-1)


def loss(outputs, targets):
    total = 0.
    for logits, truth in zip(outputs, targets, strict=True):
        mask = truth[:, 4].bool()
        p, t = logits.movedim(1, -1)[mask], truth.movedim(1, -1)[mask]
        obj = logits[:, 4]
        focal = (obj.sigmoid()-truth[:, 4]).square()
        bce = F.binary_cross_entropy_with_logits(obj, truth[:, 4], reduction="none")
        total = total + (focal*bce).sum()/max(1, len(p))
        if len(p):
            total = total + 12*F.smooth_l1_loss(decode_offsets(p[:, :4]), t[:, :4], beta=.15)
            total = total + F.binary_cross_entropy_with_logits(p[:, 5:], t[:, 5:])
    return total


@torch.inference_mode()
def predict(model, rgb):
    proposals = [[] for _ in rgb]
    for out, s, a in zip(model(torch.from_numpy(rgb)), STRIDES, ANCHORS, strict=True):
        data = out.movedim(1, -1)
        prob, cls = data[..., 5:].sigmoid().max(-1)
        score = prob*data[..., 4].sigmoid()
        n, j, i = (score >= .05).nonzero(as_tuple=True)
        offsets = decode_offsets(data[n, j, i, :4])
        xy = (torch.stack((i, j), dim=1)+offsets[:, :2])*s
        half = offsets[:, 2:]*a/2
        boxes = torch.cat((xy-half, xy+half, score[n, j, i, None], cls[n, j, i, None]), dim=1)
        for index, box in zip(n.tolist(), boxes.numpy(), strict=True):
            proposals[index].append(box)
    return [det.nms(np.array(p).reshape(-1, 6)) for p in proposals]


def select(rows, preds):
    # Thresholds from Validation only. Prefer higher confidence on exact F1 ties.
    best = []
    for cls in range(2):
        matched = det.matches(rows, preds, cls)
        best.append(max((det.scores(matched, i/100)["f1"], i/100) for i in range(10, 96, 5)))
    return [x[1] for x in best], sum(x[0] for x in best)/2


def fit(train, val):
    torch.manual_seed(SEED)
    net = GridYOLO()
    optim = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS, eta_min=.0002)
    x, y = torch.from_numpy(train[0]), encode(train[1])
    vx, vy = torch.from_numpy(val[0]), encode(val[1])
    history, best, checkpoint = [], -1., None
    for epoch in range(1, EPOCHS+1):
        net.train()
        errors = []
        for idx in torch.randperm(len(x)).split(BATCH):
            optim.zero_grad(set_to_none=True)
            value = loss(net(x[idx]), [t[idx] for t in y])
            value.backward()
            optim.step()
            errors.append(value.item())
        net.eval()
        with torch.no_grad():
            valid = loss(net(vx), vy).item()
            preds = predict(net, val[0])
            cuts, f1 = select(val[1], preds)
        history.append(dict(epoch=epoch, train_loss=np.mean(errors), validation_loss=valid,
                            val_macro_f1=f1, cube=cuts[0], bin=cuts[1], lr=schedule.get_last_lr()[0]))
        if f1 > best or (f1 == best and valid < checkpoint["validation_loss"]):
            best = f1
            checkpoint = dict(weights=copy.deepcopy(net.state_dict()), epoch=epoch,
                              cuts=cuts, validation_loss=valid)
        schedule.step()
        print(epoch, history[-1], flush=True)
    write("learning.csv", history)
    net.load_state_dict(checkpoint["weights"])
    torch.save(checkpoint, OUT/"grid_yolo.pt")
    return net.eval(), checkpoint


def evaluate(method, infer, imgs, rows, cuts):
    for img in imgs[:12]:
        infer(img)
    times, predictions = [], []
    for img in imgs:
        start = perf_counter()
        predictions.append(infer(img))
        times.append((perf_counter()-start)*1000)
    result = dict(all=det.summary(rows, predictions, cuts),
                  normal=det.summary(rows, predictions, cuts, det.NORMAL),
                  latency_ms=np.percentile(times, [50, 95]).tolist())
    result["gate"] = det.detection_pass(result["normal"])
    details = []
    for kind in scenes.KINDS:
        metrics = det.summary(rows, predictions, cuts, [kind])
        for name, values in metrics.items():
            details.append(dict(method=method, kind=kind, category=name, **values))
    return result, details, predictions, times


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, val = load("train"), load("validation")
    seen = {img.tobytes() for dataset in (train, val) for img in dataset[0]}
    assert len(seen) == len(train[0])+len(val[0])
    start = perf_counter()
    net, ckpt = fit(train, val)
    result = dict(source=digest(Path(__file__)), metrics=digest(Path(det.__file__)),
                  scenes=digest(Path(scenes.__file__)), checkpoint=digest(OUT/"grid_yolo.pt"),
                  seed=SEED, epoch=ckpt["epoch"], cutoffs=ckpt["cuts"], threads=torch.get_num_threads(),
                  torch=torch.__version__, numpy=np.__version__, parameters=sum(p.numel() for p in net.parameters()),
                  fit_s=perf_counter()-start)
    imgs, rows = load("test")
    assert len(seen.union(img.tobytes() for img in imgs)) == len(seen)+len(imgs)
    details, per_image = [], []
    for method, infer, cuts in (("rgb", det.rgb_boxes, [1., 1.]),
                                ("yolo", lambda img: predict(net, img[None])[0], ckpt["cuts"])):
        metrics, stats, preds, times = evaluate(method, infer, imgs, rows, cuts)
        result[method] = metrics
        details.extend(stats)
        for row, p, ms in zip(rows, preds, times, strict=True):
            per_image.append(dict(method=method, seed=row["seed"], kind=row["kind"], ms=ms,
                boxes=json.dumps(p.tolist()), gt=json.dumps(row["gt"]),
                cube_only=int(det.choose(p, cuts, False) is not None),
                with_bin=int(det.choose(p, cuts, True) is not None)))
        print(method, metrics, flush=True)
    result["process_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    write("strata.csv", details)
    write("detections.csv", per_image)
    (OUT/"detection.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
