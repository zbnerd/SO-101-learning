"""Ubuntu Viewer. Display archived positions only, without physics stepping or inference."""
import argparse
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np

import phase09_objects as obj
from phase09_mujoco import REV, NAMES, indices

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path.home()/".cache/huggingface/hub/models--lerobot--so101-tabletop-mujoco/snapshots"/REV
ARCHIVE = ROOT/"figures/phase09/scale/replay.json.gz"
LABELS = ("classic", "bc_100", "act_100", "diffusion_100")


def times(record):
    steps = np.arange(len(record["pose"])) * obj.SUBSTEPS
    return np.minimum(steps, record["substeps"]) * record["dt"]


def load(path=ARCHIVE):
    data = json.loads(gzip.decompress(path.read_bytes()))
    records = [data[k] for k in LABELS]
    for k, r in zip(LABELS, records, strict=True):
        if (r["label"] != k or r["initial"] != records[0]["initial"]
                or r["seed"] != 2951000 or r["shape"] != "round_bin"
                or r["bin"] != records[0]["bin"] or r["phase"][-1] != r["stop"]
                or np.shape(r["pose"]) != (len(r["phase"]), 13)
                or len(r["pose"]) != 1+(r["substeps"]+19)//20
                or not np.all(np.diff(times(r))>0)):
            raise ValueError(f"Invalid replay for {k}")
    return records


def export(r, folder):
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = folder/f"9n_{r['seed']}_{r['label']}_{stamp}.csv"
    with dest.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame","simulation_s","state",*NAMES,"cube_x","cube_y","cube_z",
                    "cube_qw","cube_qx","cube_qy","cube_qz"])
        for i, t in enumerate(times(r)):
            w.writerow([i, t, r["phase"][i], *(np.asarray(r["pose"][i])/r["scale"])])
    return dest


def display_contacts(model, data):
    """Geometry at the displayed pose. Rounded coordinates cannot replay contact forces."""
    def part(geom):
        bid = model.geom_bodyid[geom]
        if model.body_rootid[bid] == model.body("base").id:
            return "robot"
        return model.body(bid).name if bid else model.geom(geom).name
    return sorted({"+".join(sorted([part(i),part(j)])) for i,j in data.contact.geom})


def alarms():
    path = ROOT/"results/phase09-scale-v1/display_check.csv"
    with path.open() as f:
        return {r["key"]:r["terminal_pairs"] for r in csv.DictReader(f) if r["mode"]=="raw"}


def scene(mj, assets):
    # Match phase09_catalog.build's XML round trip, including its numeric precision.
    with TemporaryDirectory() as folder:
        xml = Path(folder)/"display.xml"
        model = obj.build(mj, assets.resolve(), circular=True)
        mj.mj_saveLastXML(str(xml),model)
        return mj.MjModel.from_xml_path(str(xml))


def replay_bindings(mj, view):
    """MuJoCo also applies its native shortcuts when it calls key_callback."""
    bindings = {str(i): (view.opt.geomgroup, i) for i in range(1, 5)}
    for flags, names in ((view.opt.flags, mj.mjVISSTRING),
                         (view.user_scn.flags, mj.mjRNDSTRING)):
        for i, (_, _, key) in enumerate(names):
            if key and key in "TWFRMX":
                bindings[key] = (flags, i)
    return {key: (flags, i, flags[i]) for key, (flags, i) in bindings.items()}


def main():
    import mujoco as mj
    import mujoco.viewer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--policy", choices=LABELS, default=LABELS[0])
    parser.add_argument("--speed", type=float, choices=[.25,.5,1.,2.,4.], default=1.)
    parser.add_argument("--check", action="store_true", help="Exercise viewer controls, print JSON and close")
    args = parser.parse_args()
    records = load()
    terminal = alarms()
    m = scene(mj,args.assets)
    qa = indices(mj,m)[0]
    b = m.body("bin")
    b.pos[:], b.quat[:] = records[0]["bin"][:3], records[0]["bin"][3:]
    m.geom_rgba[m.geom_bodyid == b.id] = [.10,.49,.91,1.]
    m.geom("block_shape").rgba[:] = [.89,.19,.11,1.]
    m.light_castshadow[:] = False
    d = mj.MjData(m)
    for j, name in enumerate(obj.ITEMS):
        d.joint(name+"_free").qpos[:3] = [-4,-j,-5]
    cube = d.joint("block_free").qpos
    keys = SimpleQueue()
    selected = LABELS.index(args.policy)
    paused = False
    elapsed = 0.
    visited, saved, ends, gaps = {}, set(), {}, {}
    # The check uses the same key handler, without sending keystrokes to the desktop.
    script = iter("1 T WFRMX X2R2TMX3WMX4FMX") if args.check else None
    # MuJoCo 3.3.7 on Ubuntu launches a daemon render loop. Handle.close()
    # requests exit but the loop must finish before Python destroys GLFW.
    existing = set(threading.enumerate())
    with mj.viewer.launch_passive(m, d, key_callback=keys.put,
                                  show_left_ui=False, show_right_ui=False) as view:
        rendering = [t for t in threading.enumerate() if t not in existing and t.daemon]
        with view.lock():
            bindings = replay_bindings(mj, view)
        previous = time.monotonic()
        while view.is_running():
            now = time.monotonic()
            if script:
                event = next(script, None)
                if event is None:
                    break
                keys.put(ord(event))
            elif not paused:
                elapsed += (now-previous)*args.speed
            previous = now
            with view.lock():
                if script and event in "1234":
                    # Queue injection alone bypasses MuJoCo's numeric hotkeys.
                    view.opt.geomgroup[int(event)] ^= 1
                # The render thread can apply the toggle before or after the
                # callback. Keep only the options bound to replay keys fixed.
                for flags, index, initial in bindings.values():
                    flags[index] = initial
                while not keys.empty():
                    key = keys.get()
                    if 49 <= key <= 52 or key == ord("R"):
                        if key != ord("R"):
                            selected = key-49
                        elapsed, paused = 0., False
                    elif key == 32:
                        if paused and elapsed >= times(records[selected])[-1]:
                            elapsed, paused = 0., False
                        else:
                            paused = not paused
                    elif key in (ord("T"), ord("W")):
                        name = "top" if key == ord("T") else "wrist_cam"
                        view.cam.fixedcamid = m.camera(name).id
                        view.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                    elif key == ord("F"):
                        view.cam.type = mj.mjtCamera.mjCAMERA_FREE
                    elif key == ord("M"):
                        elapsed = times(records[selected])[-1]/2
                    elif key == ord("X"):
                        elapsed = times(records[selected])[-1]
                r = records[selected]
                axis = times(r)
                elapsed = min(elapsed, axis[-1])
                i = int(np.searchsorted(axis,elapsed,side="right")-1)
                q = np.asarray(r["pose"][i])/r["scale"]
                d.time = axis[i]
                d.qpos[qa], cube[:] = q[:6], q[6:]
                cube[3:] /= np.linalg.norm(cube[3:])
                mj.mj_forward(m,d)
                if i+1 == len(axis):
                    paused = True
                if script:
                    np.testing.assert_allclose(d.body("block").xpos,q[6:9],atol=1.e-6)
                    np.testing.assert_allclose(d.body("bin").xpos,r["bin"][:3],atol=1.e-6)
                    np.testing.assert_allclose(d.qpos[qa],q[:6],atol=1.e-6)
                    assert np.isfinite(d.cam_xpos).all()
                    cam = ("free" if view.cam.type==mj.mjtCamera.mjCAMERA_FREE
                           else m.camera(view.cam.fixedcamid).name)
                    visited.setdefault(r["label"],[]).append([i,cam,paused,r["phase"][i]])
                    if i+1 == len(axis):
                        ends[r["label"]] = display_contacts(m,d)
                        gaps[r["label"]] = [
                            float(c.dist)*1000 for c in d.contact
                            if m.geom("table").id in c.geom and
                            any(m.body_rootid[m.geom_bodyid[g]] == m.body("base").id for g in c.geom)]
            if selected not in saved and not args.check:
                print(export(r,ROOT/"results/phase09_playback"),flush=True)
                saved.add(selected)
                previous = time.monotonic()
            info = ""
            if i+1==len(axis):
                pairs = ", ".join(display_contacts(m,d)) or "-"
                info = (f"\nKaggle alarm pair: {terminal.get(r['label']) or '-'}"
                        f"\nDisplayed geometry: {pairs}")
            view.set_texts((None,None,
                f"9n  |  {r['seed']}   {r['label']}   {args.speed:g}x   {d.time:.2f} s"
                f"\n{r['phase'][i]}   {'PAUSE' if paused else 'REPLAY'}{info}"
                "\n1 FSM   2 BC   3 ACT   4 Diffusion"
                "\nT top   W wrist   F free   Space play/pause   R restart   M middle   X end", ""))
            view.sync()
            if script:
                with view.lock():
                    assert view.opt.geomgroup[2], "Robot visual meshes are hidden"
                    assert all(flags[index] == initial for flags, index, initial in bindings.values())
            time.sleep(.08 if script else .008)
    for thread in rendering:
        thread.join(timeout=5)
        if thread.is_alive():
            raise RuntimeError("Viewer thread did not finish closing")
    if args.check:
        for r in records:
            section = visited[r["label"]]
            assert section[0][0]==0 and section[-1][0]==len(r["pose"])-1
            assert section[-1][2:] == [True,r["stop"]]
        assert visited["classic"][1][2] and not visited["classic"][3][2]
        assert visited["classic"][-2][:3] == [0, "free", False]
        assert [row[0] for row in visited["bc_100"][:3]] == [0, 0, 0]
        assert {row[1] for row in visited["classic"]}=={"free","top","wrist_cam"}
        assert "robot+table" in ends["act_100"] and "robot+robot" in ends["bc_100"]
        assert "bin+block" in ends["classic"]
        print(json.dumps(dict(seed=records[0]["seed"],mujoco=mj.__version__,revision=REV,
                              mode="viewer_scripted_replay",samples=visited,
                              archived_pairs=terminal,terminal_geometry=ends,table_gaps_mm=gaps),indent=2))


if __name__=="__main__":
    main()
