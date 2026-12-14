"""Matched single-instruction BC models, frozen YOLO embeddings, Kaggle CPU interface check."""
from pathlib import Path
import json
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

import phase05_visual_features as vf
import phase05_yolo_check as api

BASELINE = "6be0b7e10bec76bd5ff84b9dd25f8b6e2e68e0e741081392bed037f29223e084"
MODEL_INFO = "1d8a94440478c15447c0cc157ca25407ab04ccb79fa9239d9a835f1b0c17dcbd"
CONFIGS = {"state": (0, None), "history": (8, None), "cnn": (0, "cnn"),
           "resnet": (0, "resnet"), "vit": (0, "vit"), "yolo": (0, "yolo"),
           "history_cnn": (8, "cnn")}
OUT = Path("/kaggle/working/bc_check")


def setup():
    wheel, = api.ROOT.rglob(api.WHEEL)
    api.install(wheel)
    for label in ("cpu","0","1"):
        Path(f"/kaggle/temp/so101_yolo_{label}").mkdir(parents=True, exist_ok=True)


def backbone(device):
    path, = api.ROOT.rglob("yolo11n-seg.pt")
    check, = api.ROOT.rglob("model_check.json")
    assert api.digest(check) == MODEL_INFO and api.digest(path) == json.loads(check.read_text())["weight_sha256"]
    assert api.digest(Path(api.__file__)) == json.loads(check.read_text())["source_sha256"]
    label = device.index if device.type == "cuda" else "cpu"
    layers = api.load_model(path,label).model.model[:11]
    assert len(layers) == 11 and all(layer.f == -1 for layer in layers)
    return layers.requires_grad_(False).eval().to(device)


@torch.no_grad()
def frozen_features(net, rgb):
    maps = net(rgb.flatten(0,1))
    assert maps.shape == (2*len(rgb),256,3,4)
    return maps.mean((-2,-1)).reshape(len(rgb),2,256)


def load_data(device):
    path, = api.ROOT.rglob("bc_baselines.json")
    cache, = api.ROOT.rglob("paired_5hz.npz")
    assert api.digest(path) == BASELINE
    report = json.loads(path.read_text())
    data = path.with_name("bc_data.npz")
    assert report["selected_history"] == 8 and report["split_sha256"] == vf.SPLIT
    assert api.digest(data) == report["data_sha256"] and api.digest(cache) == report["cache_sha256"]
    with np.load(data,allow_pickle=False) as p, np.load(cache,allow_pickle=False) as c:
        keep = p["image_index"]
        for k in ("episode","frame","train"):
            assert np.array_equal(p[k],c[k][keep])
        assert len(keep) == len(np.unique(keep)) == 4317 and (p["frame"] >= 8).all()
        x,y = (torch.as_tensor(p[k],device=device,dtype=torch.float32) for k in ("x","y"))
        train,ep = (torch.as_tensor(p[k],device=device) for k in ("train","episode"))
        rgb = torch.from_numpy(c["images"][keep]).to(device).permute(0,1,4,2,3).float()/255
        stats = {k:torch.from_numpy(p[k]) for k in ("mean","sd","action_sd")}
    assert x.shape == (4317,54) and y.shape == (4317,6) and rgb.shape == (4317,2,3,96,128)
    assert int(train.sum()) == 3827 and not torch.isin(ep[train],ep[~train]).any()
    assert len(ep[train].unique()) == 34 and len(ep[~train].unique()) == 5
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    sd,mu = torch.std_mean(rgb[train],dim=(0,3,4),keepdim=True,correction=0)
    assert torch.all(sd>0)
    stats.update(rgb_sd=sd.cpu(),rgb_mean=mu.cpu())
    return x,y,train,ep,rgb,stats


class Policy(nn.Module):
    """Predict standardized command minus current position, given causal observations."""
    def __init__(self, name):
        super().__init__()
        h, kind = CONFIGS[name]
        self.width = 6*(1+h)
        self.state = nn.Sequential(nn.Linear(self.width,64),nn.SiLU())
        self.encoder = None
        if kind == "yolo":
            self.encoder = nn.Linear(256,64)
        elif kind is not None:
            self.encoder = vf.VisualProbe(kind,"both").encoder
        self.head = nn.Sequential(nn.Linear(192 if self.encoder is not None else 64,128),
                                  nn.SiLU(),nn.Linear(128,6))

    def forward(self,x,visual=None):
        z = self.state(x[:,:self.width])
        if self.encoder is not None:
            tokens = self.encoder(visual.flatten(0,1)).reshape(len(z),128)
            z = torch.cat((z,tokens),dim=1)
        return self.head(z)


def select_input(name, normalized_images, embeddings):
    kind = CONFIGS[name][1]
    if not kind:
        return None
    return embeddings if kind == "yolo" else normalized_images


@torch.no_grad()
def check():
    start = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(43)
    setup()
    device = torch.device("cpu")
    x,y,tr,ep,rgb,stats = load_data(device)
    path, = api.ROOT.rglob("bc_baselines.json")
    baseline = json.loads(path.read_text())
    # Recover the four published Validation errors without re-fitting the linear models.
    gaps = {}
    with np.load(path.with_name("bc_data.npz")) as data, np.load(path.with_name("bc_ridge.npz")) as weights:
        mask = ~data["train"]
        for h in baseline["histories"]:
            k = f"ridge_h{h}"
            pred = data["x"][mask,:6*(1+h)] @ weights[k+"_coef"].T + weights[k+"_intercept"]
            score = float(np.sqrt(np.mean((pred-data["y"][mask])**2)))
            gaps[k] = abs(score-baseline["scores"][k]["validation"]["rmse"])
    assert max(gaps.values()) < 1e-10
    batch = tr.nonzero().flatten()[:4]
    frozen = backbone(device)
    emb = frozen_features(frozen,rgb[batch])
    assert torch.isfinite(emb).all()
    im = (rgb[batch]-stats["rgb_mean"])/stats["rgb_sd"]
    models = {}
    for name in CONFIGS:
        net = Policy(name).eval()
        result = net(x[batch],select_input(name,im,emb))
        assert result.shape == (4,6) and torch.isfinite(result).all()
        models[name] = dict(output=list(result.shape), parameters=sum(p.numel() for p in net.parameters()))
    report = dict(source_sha256=api.digest(Path(__file__)), encoder_sha256=api.digest(Path(vf.__file__)),
                  baseline_sha256=BASELINE, split_sha256=vf.SPLIT, model_check_sha256=MODEL_INFO,
                  data_sha256=baseline["data_sha256"], cache_sha256=baseline["cache_sha256"],
                  validation_abs_gaps=gaps, torch=str(torch.__version__), numpy=np.__version__,
                  frozen_parameters=sum(p.numel() for p in frozen.parameters()), yolo_embedding=list(emb.shape),
                  models=models, seconds=perf_counter()-start)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"bc_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report,flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--install"]:
        setup()
    else:
        check()
