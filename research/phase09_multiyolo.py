"""Kaggle CPU. RGB-only grid YOLO with dynamic C, raw or transferred features."""
import copy
import json
from pathlib import Path
import resource
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn

import phase05_yolo_check as pinned
import phase09_yolo as old
import phase09_multiscore as score
from phase09_multiscore import h, ins, cat, metrics

SCALES = ((4, 9.), (8, 29.))
EPOCHS = 16


def backbone():
    wheel, = h.INPUT.rglob(pinned.WHEEL)
    weights, = h.INPUT.rglob("yolo11n-seg.pt")
    assert h.digest(weights) == "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"
    pinned.install(wheel)
    layers = pinned.load_model(weights, "cpu").model.model
    return layers[:5].eval().requires_grad_(False)


class MultiGrid(nn.Module):
    def __init__(self, nclasses, frozen=None):
        super().__init__()
        self.frozen = frozen
        if frozen is None:
            self.fine = nn.Sequential(nn.PixelUnshuffle(2), old.conv(12,16,2), old.conv(16,24), old.conv(24,24))
            self.coarse = nn.Sequential(old.conv(24,32,2), old.conv(32,32), old.conv(32,32))
        else:
            a, b = self.extract(torch.zeros(1, 192, 256, 3))
            self.fine = nn.Sequential(old.conv(a.shape[1],24), old.conv(24,24))
            self.coarse = nn.Sequential(old.conv(b.shape[1],32), old.conv(32,32))
        self.heads = nn.ModuleList(nn.Conv2d(c, 5+nclasses, 1) for c in (24,32))
        for head in self.heads:
            nn.init.constant_(head.bias[4], -4.)

    @torch.no_grad()
    def extract(self, images):
        x = images.permute(0,3,1,2).float()/255.
        for i, layer in enumerate(self.frozen.eval()):
            x = layer(x)
            if i == 2:
                fine = x
        return fine, x

    def forward(self, inputs):
        if self.frozen is None:
            x = self.fine(inputs.permute(0,3,1,2).float()/255.)
            y = self.coarse(x)
        else:
            a, b = inputs if isinstance(inputs, tuple) else self.extract(inputs)
            x, y = self.fine(a), self.coarse(b)
        return self.heads[0](x), self.heads[1](y)


def targets(rows, nclasses):
    y = [torch.zeros(len(rows), 5+nclasses, 192//s, 256//s) for s, a in SCALES]
    for n, row in enumerate(rows):
        for obj in row["gt"]:
            c = obj["cls"]
            assert 0 <= c < nclasses
            x, top, r, b = obj["box"]
            k = int(max(r-x, b-top)>18)
            s, a = SCALES[k]
            u, v = (x+r)/(2*s), (top+b)/(2*s)
            for j in range(max(int(v)-1,0), min(int(v)+2,192//s)):
                for i in range(max(int(u)-1,0), min(int(u)+2,256//s)):
                    if max(abs(u-i-.5),abs(v-j-.5)) <= .8:
                        dest = y[k][n,:,j,i]
                        if dest[4] == 0:
                            dest[:5] = torch.tensor([u-i,v-j,(r-x)/a,(b-top)/a,1.])
                            dest[5+c] = 1
    return y


def decode(outputs):
    result = [[] for _ in outputs[0]]
    for out, (step, anchor) in zip(outputs, SCALES, strict=True):
        values = out.movedim(1,-1)
        prob, cls = values[...,5:].sigmoid().max(-1)
        conf = prob*values[...,4].sigmoid()
        n, j, i = (conf>=.05).nonzero(as_tuple=True)
        offsets = old.decode_offsets(values[n,j,i,:4])
        xy = (torch.stack((i,j),dim=1)+offsets[:,:2])*step
        half = offsets[:,2:]*anchor/2
        boxes = torch.cat((xy-half,xy+half,conf[n,j,i,None],cls[n,j,i,None]), dim=1)
        for index, box in zip(n.tolist(),boxes.numpy(), strict=True):
            result[index].append(box)
    final = []
    for group in result:
        p = np.array(group).reshape(-1,6)
        p = p[np.argsort(-p[:,4])[:160]]
        keep = []
        while len(p) and len(keep)<40:
            keep.append(p[0])
            p = p[1:][(p[1:,5]!=p[0,5]) | (metrics.iou(p[0,:4],p[1:,:4])<=.45)]
        final.append(np.array(keep).reshape(-1,6))
    return final


def batch(net, rgb, rows):
    images = torch.from_numpy(rgb)
    cached = None
    if net.frozen is not None:
        cached = [torch.cat(xs) for xs in zip(*(net.extract(x) for x in images.split(24)))]
    y = targets(rows, len(cat.NAMES))
    def get(indices):
        x = images[indices] if cached is None else tuple(t[indices] for t in cached)
        return x, [t[indices] for t in y]
    return get


def train(net, method, history):
    images, _, rows = score.data("train")
    data = batch(net, images, rows)
    val, _, labels = score.data("validation")
    validation = batch(net, val, labels)
    opt = torch.optim.AdamW((x for x in net.parameters() if x.requires_grad), lr=.003, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0002)
    best = None
    for epoch in range(1,EPOCHS+1):
        net.train()
        errors = []
        for idx in torch.randperm(len(rows)).split(24):
            x, y = data(idx)
            opt.zero_grad(set_to_none=True)
            loss = old.loss(net(x), y)
            loss.backward()
            opt.step()
            errors.append(loss.item())
        net.eval()
        predictions, losses = [], []
        with torch.no_grad():
            for idx in torch.arange(len(val)).split(24):
                x, y = validation(idx)
                output = net(x)
                losses.extend([old.loss(output,y).item()]*len(idx))
                predictions.extend(decode(output))
        t = ins.threshold(labels, predictions, cat.NAMES)
        f1 = float(np.mean([s["f1"] for s in ins.evaluate(labels,predictions,cat.NAMES,t)]))
        history.append(dict(method=method, epoch=epoch, train=np.mean(errors), validation=np.mean(losses),
                            f1=f1, threshold=t, lr=scheduler.get_last_lr()[0]))
        if best is None or (f1,-np.mean(losses)) > best[0]:
            best = (f1,-np.mean(losses)), epoch, t, copy.deepcopy(net.state_dict())
        scheduler.step()
        print(method, epoch, round(f1,4), flush=True)
    _, epoch, threshold, state = best
    net.load_state_dict(state)
    torch.save(dict(weights=state, classes=cat.NAMES, threshold=threshold), h.OUT/(method+".pt"))
    return epoch, threshold


def regression():
    path, = h.INPUT.rglob("boxes_test.npz")
    assert h.digest(path) == "6e5a15146fd4a7c3ef2fe62335293487d179e5999f64c8b3428a1e3362595cfa"
    with np.load(path,allow_pickle=False) as z:
        rgb = np.stack([cv2.resize(im, (256,192)) for im in z["rgb"]])
        rows = json.loads(str(z["annotations"]))
    for r in rows:
        r["kind"] = "legacy"
        for t in r["gt"]:
            t.update(cls=cat.NAMES.index(("block","round_bin")[t["cls"]]), box=np.multiply(2,t["box"]))
            t.update(color=-1, angle=0., scale=1., material="legacy")
        r.update(intensity=1., shadows=False, count=len(r["gt"]))
    return rgb, rows


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(old.SEED)
    pretrained = backbone()
    record = dict(classes=cat.NAMES, source=h.digest(Path(__file__)), seed=old.SEED, torch=torch.__version__)
    scores, history, locked = score.Scores(), [], {}
    for method, init in (("grid",None), ("transfer",pretrained)):
        torch.manual_seed(old.SEED)
        net = MultiGrid(len(cat.NAMES), init)
        start = perf_counter()
        epoch, threshold = train(net, method, history)
        record[method] = dict(epoch=epoch, threshold=threshold, fit_s=perf_counter()-start,
                              parameters=sum(p.numel() for p in net.parameters()),
                              trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                              sha=h.digest(h.OUT/(method+".pt")))
        locked[method] = net.eval()
    h.write("grid_learning.csv", history)
    for split in ("test", "variant", "unknown", "partial", "hidden", "legacy"):
        if split == "legacy":
            rgb, rows = regression()
        else:
            rgb, _, rows = score.data(split)
        for method, net in locked.items():
            preds, times = [], []
            with torch.inference_mode():
                for image in rgb:
                    start = perf_counter()
                    preds.extend(decode(net(torch.from_numpy(image[None]))))
                    times.append(1000*(perf_counter()-start))
            scores.add(method, rows, preds, record[method]["threshold"], times,
                       sum(p.numel()*p.element_size() for p in net.parameters()))
            print(method, split, scores.summary[-1], flush=True)
    scores.write("grid")
    record["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    (h.OUT/"grid.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    main()
