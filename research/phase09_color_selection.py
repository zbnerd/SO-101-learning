"""Score frozen RGB YOLO and color/shape classifiers on the same no-motion requests."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch

import phase09_multiyolo as yolo
import phase09_select as sel
from phase09_multiscore import h, cat, ins


def load():
    manifest, = h.INPUT.rglob("grid.json")
    report = json.loads(manifest.read_text())
    assert report["source"] == h.digest(Path(yolo.__file__))
    models = {}
    for name in ("grid", "transfer"):
        path = manifest.with_name(name+".pt")
        assert h.digest(path) == report[name]["sha"]
        weights = torch.load(path, map_location="cpu", weights_only=True)
        model = yolo.MultiGrid(len(cat.NAMES), yolo.backbone() if name == "transfer" else None)
        model.load_state_dict(weights["weights"])
        models[name] = model.eval(), weights["threshold"]
    data, = h.INPUT.rglob("regions.json")
    cuts = json.loads(data.read_text())["locked_thresholds"]
    for mode in ("rgb", "hsv"):
        models[mode] = joblib.load(data.with_name(mode+".joblib")), cuts[mode]
    return models


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    models = load()
    t = sel.scene.Table()
    rows = []
    with t.mj.Renderer(t.m, height=192, width=256) as renderer:
        for k, (kind, n) in enumerate((("normal",102),("repeat",24),("absent",34),("unknown",32),
                                       ("partial",34),("hidden",34))):
            for i in range(n):
                seed = 910000+k*1000+i
                name, props = sel.arrangement(kind, i, seed)
                q = t.configure(seed, True)
                if kind in ("partial","hidden"):
                    _, _, camera = t.capture(renderer)
                    xy = props[0]["xy"]
                    at = xy+(camera.origin[:2]-xy)*(.18/camera.origin[2])
                    if kind == "partial":
                        at[0] += .08
                    t.m.geom("shade").pos[:] = [*at,.18]
                    t.clear(q)
                    t.mj.mj_forward(t.m, t.d)
                ref, empty, _ = t.capture(renderer)
                t.place(props)
                rgb, z, cam, ids = t.capture(renderer, True)
                gt = t.labels(ids,props)
                for method, (model, cut) in models.items():
                    start = perf_counter()
                    if method in ("rgb", "hsv"):
                        p = ins.classify(model,ins.extract(rgb,None,ref,None,cam,method))
                    else:
                        p, = yolo.decode(model(torch.from_numpy(rgb[None])))
                    valid = p[(p[:,4]>=cut) & (p[:,5]>=0)]
                    accepted = []
                    for b in valid:
                        c = int(b[5])
                        if cat.NAMES[c] in cat.OBJECTS and (name == cat.NAMES[c] or kind=="unknown"):
                            accepted.append(b)
                    ms = 1000*(perf_counter()-start)
                    # Same leftmost image ID convention. Without individual IDs, defer ambiguity.
                    target = None
                    if accepted and (len(accepted)==1 or kind=="repeat"):
                        target = min(accepted,key=lambda b:b[0])
                    if kind=="unknown":
                        # Audit any known prediction on the novel object, independently of the request.
                        target = next((b for b in accepted if any(o["cls"]==-1 and
                            yolo.metrics.iou(b[:4], np.array([o["box"]]))[0]>=.5 for o in gt)), None)
                    ok, err = False, None
                    if target is not None and kind in ("normal","repeat"):
                        xyz = cam.plane([(target[:2]+target[2:4])/2-.5],cat.PARTS[int(target[5])].height_mm*.001)
                        err = 1000*min(np.linalg.norm(o["xy"]-xyz[0,:2]) for o in gt if o["cls"]==int(target[5]))
                        ok = err <= 10
                    rows.append(dict(method=method, seed=seed, kind=kind, name=name, allowed=int(target is not None),
                                     success=int(ok), wrong=int(target is not None and not ok), err_mm=err, ms=ms))
            print(kind, flush=True)
    h.write("color_selection.csv",rows)
    (h.OUT/"color_selection.json").write_text(json.dumps(dict(source=h.digest(Path(__file__)),
         records=len(rows), hash=h.digest(h.OUT/"color_selection.csv")),indent=2)+"\n")


if __name__ == "__main__":
    main()
