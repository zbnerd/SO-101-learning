"""Kaggle CPU only. Replay recorded commands after scoring, independently verify the rendered pair."""
import csv
import json
import sys

import cv2
import numpy as np

from phase09_lift import cam, old, h, fixture, audit, STRESS


def read(split, name):
    with (h.OUT/f"{split}_{name}.csv").open() as f:
        return list(csv.DictReader(f))


def overlay(image, tag, row, end):
    image[:62] = image[-55:] = (37, 26, 16)
    lines = [(24, tag), (49, f"{row['stage'].upper()}    {float(row['t']):.2f} s     {end}"),
             (328, f"Rise {float(row['height_mm']):5.1f} mm    Slip {float(row['slip_mm']):5.2f} mm"),
             (351, f"L {float(row['left_n']):4.2f} N    R {float(row['right_n']):4.2f} N")]
    for y, line in lines:
        cv2.putText(image, line, (12,y), cv2.FONT_HERSHEY_SIMPLEX,
                    .58, (183,244,230) if y!=49 else (100,208,255), 1, cv2.LINE_AA)


def render(split, trial, records, model):
    seed, method, condition = int(trial["seed"]), trial["method"], trial["condition"]
    t = cam.ParkedRig()
    fixture(t, **STRESS[condition])
    t.background = cam.Table()
    t.background.configure(1, False)
    t.background.place([])
    p = cam.paths.Planner(cam.trial.scenes.setup())
    p.m.opt.enableflags = t.m.opt.enableflags
    with t.mj.Renderer(t.m, height=192, width=256) as r, t.mj.Renderer(
            t.background.m, height=192, width=256) as blank:
        t.blank_renderer = blank
        pre, status = old.initial(t, r, model, p, seed)
        assert pre and status == "ready"
        assert old.run(t, r, p, seed, pre, method, [], {}, []) == "finished"
    origin = (t.d.body("block").xpos[2], t.tcp(), audit.relative(t.d))
    v = t.mj.MjvCamera()
    t.mj.mjv_defaultCamera(v)
    v.lookat[:] = [.177,.15,.045]
    v.distance, v.azimuth, v.elevation = .25, 52., -20.
    t.m.vis.map.znear = .001
    frames, error = [], 0.
    with t.mj.Renderer(t.m, height=360, width=480) as r:
        for i, row in enumerate(records):
            cmd = [float(row[k]) for k in ("pan","shoulder","elbow","flex","roll","jaw_cmd")]
            t.d.ctrl[t.ua] = cmd
            for _ in range(int(row["substeps"])):
                t.mj.mj_step(t.m, t.d)
            t.mj.mj_forward(t.m, t.d)
            actual = audit.label(t, origin)
            for k in ("height_mm", "tcp_mm", "slip_mm", "left_n", "right_n"):
                error = max(error, abs(actual[k]-float(row[k])))
            r.update_scene(t.d, camera=v, scene_option=t.opts)
            img = r.render()[..., ::-1].copy()
            overlay(img, f"{seed}   {method}   {condition}", row,
                    trial["result"].upper() if i == len(records)-1 else "")
            frames.append(img)
    assert frames and error < 1e-4, error
    return frames, error


def movie(split, pair, trace, model):
    clips, checks = [], []
    for trial in pair:
        seq = [x for x in trace if all(x[k] == trial[k] for k in ("seed","method","condition"))]
        clip, err = render(split, trial, seq, model)
        clips.append(clip)
        checks.append(dict(seed=int(trial["seed"]), method=trial["method"], condition=trial["condition"],
                           result=trial["result"], frames=len(seq), max_error_mm_or_n=err))
    name = split+"_comparison"
    path = h.OUT/(name+".mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960,360))
    assert writer.isOpened()
    n = max(map(len, clips))+30
    for i in range(n):
        frame = np.hstack([c[min(i,len(c)-1)] for c in clips])
        writer.write(frame)
    writer.release()
    cap = cv2.VideoCapture(str(path))
    decoded = 0
    errors = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ref = np.hstack([c[min(decoded,len(c)-1)] for c in clips])
        errors.append(float(cv2.absdiff(ref,frame).mean()))
        decoded += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert decoded == n and abs(fps-30)<.01 and max(errors)<10
    (h.OUT/(name+".json")).write_text(json.dumps(dict(checked=checks, decoded=decoded, fps=fps,
        freeze_frames=30, max_pixel_mae=max(errors), sha256=h.digest(path)), indent=2))


def main(split):
    if split not in ("test","stress"):
        return
    trials = read(split,"trials")
    trace = read(split,"trace")
    available = [x for x in trials if x["permit"]=="1"]
    for a in available:
        if a["condition"]!="base" or a["hold"]!="1":
            continue
        for b in available:
            if a["seed"] != b["seed"]:
                continue
            if (split=="test" and b["method"]!=a["method"]) or (
                    split=="stress" and b["condition"]=="slick" and b["hold"]=="0"):
                movie(split, [a, b], trace, cam.policy.load())
                return
    print("No matching pair for", split)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
