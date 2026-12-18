"""Ubuntu native MuJoCo. Read-only replay of selected Kaggle 9o trials."""

import argparse
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

import phase09_objects as obj
from phase09_goal_viewer import ASSETS, Display, Player, SPEEDS, indices
from phase09_range_viewer import show, MARKS

ARCHIVE = Path(__file__).resolve().parents[1] / "figures/phase09/fleet/replay.zip"
# phase09_table palette copied to avoid importing camera/OpenCV dependencies for playback.
PALETTE = np.array(
    [
        [0.89, 0.19, 0.11],
        [0.1, 0.49, 0.91],
        [0.15, 0.79, 0.41],
        [0.9, 0.7, 0.07],
        [0.69, 0.21, 0.65],
        [0.14, 0.13, 0.16],
        [0.93, 0.93, 0.92],
    ]
)


def read(archive=ARCHIVE):
    tracks = {}
    with ZipFile(archive) as z:
        for member in sorted(z.namelist()):
            seed = int(Path(member).stem.split("_")[-1])
            with np.load(BytesIO(z.read(member)), allow_pickle=False) as src:
                r = dict(src)
            times = r["time"]
            n, m = len(times), len(r["names"])
            assert n and times[0] == 0 and np.all(np.diff(times) > 0)
            assert len(set(r["names"])) == m and r["xyz"].shape == (n, m, 7)
            assert r["q"].shape == (n, 6) and np.isfinite(r["q"]).all()
            assert r["state"].shape == (n,) and np.isfinite(r["xyz"]).all()
            assert len(r["force"]) == n - 1
            names = list(r["names"])
            (dest,) = [x for x in names if x in ("round_bin", "square_bin")]
            r["meta"] = {"shape": dest}
            r["bin"] = r["xyz"][0, names.index(dest)]
            r["cube"] = (
                r["xyz"][:, names.index("block")]
                if "block" in names
                else np.tile([-4, -1, -5, 1, 0, 0, 0], (n, 1))
            )
            assert seed not in tracks
            tracks[seed] = r
    return tracks


class FleetDisplay(Display):
    def __init__(self, mj, assets):
        import phase09_catalog as cat

        folder = assets.resolve()
        with TemporaryDirectory() as td:
            xml = Path(td) / "fleet.xml"
            base = obj.build(mj, folder, circular=False)
            mj.mj_saveLastXML(str(xml), base)
            root = ET.parse(xml).getroot()
            root.find("compiler").set("meshdir", str(folder / "robotstudio_so101/assets"))
            world = root.find("worldbody")
            cube = deepcopy(world.find("body[@name='block']"))
            for node in cube.iter():
                if "name" in node.attrib:
                    node.set("name", "second_" + node.get("name"))
            world.append(cube)
            world.find("body[@name='bin']").set("name", "square_bin")
            obj.round_bin(ET.SubElement(world, "body", name="round_bin", pos=".18 .15 0"))
            for name in cat.OBJECTS[4:]:
                cat.new_prop(world, name)
            m = self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.mj, self.d = mj, mj.MjData(m)
        self.qa = indices(mj, m)[0]
        self.names = (*obj.ITEMS, *cat.OBJECTS[4:], "second_block")
        self.geom = {n: m.geom_bodyid == m.body(n).id for n in (*self.names, *cat.DESTS)}
        m.light_castshadow[:] = False

    def frame(self, r, i):
        d, m = self.d, self.m
        for name in ("round_bin", "square_bin"):
            m.body(name).pos[:] = [-3, -2, 0]
        for j, name in enumerate(self.names):
            d.joint(name + "_free").qpos[:] = [-4, -j, -5, 1, 0, 0, 0]
        d.time = r["time"][i]
        d.qpos[self.qa] = r["q"][i]
        for name, pose, color in zip(r["names"], r["xyz"][i], r["colors"], strict=True):
            m.geom_rgba[self.geom[name]] = [*PALETTE[color], 1.0]
            if name.endswith("_bin"):
                m.body(name).pos[:], m.body(name).quat[:] = pose[:3], pose[3:]
            else:
                d.joint(name + "_free").qpos[:] = pose
        self.mj.mj_forward(m, d)
        for name, pose in zip(r["names"], r["xyz"][i], strict=True):
            np.testing.assert_allclose(d.body(name).xpos, pose[:3], atol=1e-6)

    def annotate(self, scene, player):
        if not player.trail:
            return
        r, i, mj = player.data, player.index, self.mj

        def dot(point, radius, rgba):
            if scene.ngeom < scene.maxgeom and np.isfinite(point).all():
                mj.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, radius),
                    point,
                    np.eye(3).ravel(),
                    np.array(rgba, np.float32),
                )
                scene.ngeom += 1

        dot(r["estimate"], 0.006, [0.98, 0.66, 0.05, 1])
        dot(r["pre"], 0.004, [0.93, 0.29, 0.78, 1])
        dot(r["destination"], 0.004, [0.93, 0.29, 0.78, 1])
        if str(r["request"]) in r["names"]:
            j = list(r["names"]).index(str(r["request"]))
            for pt in r["xyz"][: i + 1 : 5, j, :3]:
                dot(pt, 0.0016, [0.10, 0.75, 0.85, 0.8])


class Viewer(Player):
    group = "fleet"
    trail = False

    def __init__(self, tracks, seed=None, speed=1.0):
        self.speed = speed
        self.tracks = tracks
        self.select(
            seed
            if seed is not None
            else max(
                tracks,
                key=lambda s: (
                    int(tracks[s]["success"]),
                    int(tracks[s]["version"]),
                    int(tracks[s]["strict"]),
                    str(tracks[s]["request"]) != "block",
                    str(tracks[s]["mode"]) == "solo",
                    len(tracks[s]["time"]),
                ),
            )
        )

    def select(self, seed):
        self.track_key = self.seed = seed
        self.data = self.tracks[seed]
        self.elapsed, self.paused = 0.0, True

    def key(self, k):
        if k == "O":
            self.trail = not self.trail
        elif k in "SABMYNQ":
            keys = sorted(self.tracks)
            for i in range(1, len(keys) + 1):
                seed = keys[(keys.index(self.seed) + (-i if k == "A" else i)) % len(keys)]
                r = self.tracks[seed]
                if k == "B" and r["request"] == self.data["request"]:
                    continue
                if k == "M" and len(r["names"]) <= 2:
                    continue
                if k == "Q" and (str(r["mode"]) not in ("mixed", "twin") or len(r["time"]) < 2):
                    continue
                if k == "N" and len(r["time"]) < 2:
                    continue
                if k in "YN" and int(r["success"]) != int(k == "Y"):
                    continue
                self.select(seed)
                break
        elif k in MARKS:
            found = np.flatnonzero(self.data["state"] == MARKS[k])
            if found.size:
                self.elapsed, self.paused = max(0.0, self.data["time"][found[0]] - 0.3), False
        elif k in " []RX":
            super().key(k)

    @property
    def demo(self):
        return "XSAFTWGR[]LBMNYQO" + "XS" * len(self.tracks)

    def overlay(self):
        r, i = self.data, self.index
        done = i == len(r["state"]) - 1
        status = str(r["reason"]) if done else "PAUSED" if self.paused else "PLAYING"
        paired = str(r["mode"]) in ("mixed", "twin")
        final = ""
        if done:
            if paired:
                final = (
                    "1/2 | second job withheld"
                    if int(r["others_preserved"])
                    else "0/2 | first job failed"
                )
            elif int(r["success"]):
                final = "HOME confirmed" + (" / Strict" if int(r["strict"]) else "")
            elif len(r["time"]) == 1:
                final = "no actuation"
            else:
                final = "incomplete"
        left = (
            f"9o v{int(r['version'])} | #{self.seed} | {str(r['request'])}  Track {int(r['track'])}  ({str(r['mode'])})\n"
            f"{r['state'][i]}     {self.elapsed:.2f} / {self.duration:.2f} s   {self.speed:g}x\n"
            f"{status}   {final}"
        )
        estimate = (
            " ".join(f"{v * 1000:.1f}" for v in r["estimate"]) if int(r["track"]) >= 0 else "unconfirmed"
        )
        forces = r["force"][i - 1] if i else [0.0, 0.0]
        target = "absent"
        if str(r["request"]) in r["names"]:
            j = list(r["names"]).index(str(r["request"]))
            target = " ".join(f"{v * 1000:.1f}" for v in r["xyz"][i, j, :3])
        right = (
            f"Scene  {'  '.join(r['names'])}\nObservation mm  {estimate}\n"
            f"Audit mm  {target}\nPads  {forces[0]:.2f} / {forces[1]:.2f} N"
        )
        bottom = (
            "A / S seed   B object   M multi   Q pair   Y first task OK   N failed   O waypoints + object trail"
            "\nG grasp    L lift    V carry    P place    J settle    H HOME"
            "\nT top   W wrist   F free    [ ] speed    Space pause    R restart    X end"
            "    |   KAGGLE REPLAY  /  NO LIVE INFERENCE"
        )
        return [(None, 0, left, ""), (None, 1, right, ""), (None, 2, bottom, "")]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--assets", type=Path, default=ASSETS)
    cli.add_argument("--speed", type=float, default=1.0, choices=SPEEDS)
    args = cli.parse_args()
    tracks = read()
    if args.seed is not None and args.seed not in tracks:
        cli.error(f"Available seeds {sorted(tracks)}")
    show(Viewer(tracks, args.seed, args.speed), args.assets, args.check, FleetDisplay, "9o Fleet")


if __name__ == "__main__":
    main()
