"""9y Ubuntu replay of verified recordings. No simulation stepping or control callbacks."""
import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import phase09_pitch_viewer as pitch

DATA = pitch.ROOT/"results/phase09-redesign-v1"
FIG = pitch.ROOT/"figures/phase09/redesign"
NAMES = dict(A="Classical FSM", B="9x J", C="Object evidence", D="Temporal evidence",
             E="Next view", F="Plan / observe", G="Integrated")
GATES = {"target_scene", "target_not_observed", "blind_zone", "blind_sweep",
         "bin_uncertain", "bin_occluded", "bin_unknown_height"}
TABLES = ("choices", "poses", "angles", "views", "stages", "requests", "looks", "receipts")


def grouped(folder, name, by="track"):
    path = folder/(name+".csv")
    out = defaultdict(list)
    if path.is_file():
        for row in pitch.read(path):
            out[row[by]].append(row)
    return out


def probe_tables(root):
    tables = {name: grouped(root/"y-probe", name, "scene") for name in ("blind", "detect")}
    for scene, rows in grouped(root/"y-dev", "clearance_posthoc", "scene").items():
        for r in rows:
            match = [o for o in tables["blind"].get(scene, ()) if o["seed"] == r["seed"]
                     and o["candidate"] == r["candidate"] and o["gate"] == r["gate"]
                     and o.get("inspected_q") == r["inspected_q"]]
            if len(match) != 1 or r["dispatch"] != "0":
                raise ValueError("Post-hoc clearance has no unique rejected pose")
            match[0]["posthoc"] = r
    return tables


def attach(probes, row):
    """Probe observations are from an independent HOME capture of the same scene."""
    return {k: [r for r in v.get(row["scene"], ())
                if r["group"] == row["group"] and int(r["seed"]) == int(row["seed"])]
            for k, v in probes.items()}


def bank(root=DATA, fig=FIG, development=False):
    audit = root/"y-audit"
    distances = grouped(audit, "audit") if not development else {}
    matches = grouped(audit, "detections") if not development else {}
    probes = probe_tables(root) if development else {"blind": {}, "detect": {}}
    tracks, scenes = {}, {}
    for job in (("y-dev",) if development else ("y-final-a", "y-final-b", "y-final-c")):
        path = root/job
        if not (path/"trials.csv").is_file():
            continue
        tables = {k: grouped(path, k) for k in TABLES}
        with ZipFile(fig/job/"replay.zip") as archive:
            for row in pitch.read(path/"trials.csv"):
                k = pitch.key(row)
                track = row["track"]
                if k in tracks or k[2] not in NAMES:
                    raise ValueError(f"Duplicate or unrecognized track {k}")
                ident = row["initial"], row["scene"], row["shape"]
                if not all(ident) or scenes.setdefault(k[:2], ident) != ident:
                    raise ValueError(f"Initial states disagree for {k}")
                with np.load(BytesIO(archive.read(track+".npz")), allow_pickle=False) as archive_item:
                    d = dict(archive_item)
                pitch.verify(row, d)
                tracks[k] = dict(d, meta=row, job=job,
                                 matches=[x for x in matches.get(track, ()) if x["matched"] == "1"],
                                 audit_min=next(iter(distances.get(track, ())), None),
                                 **attach(probes, row), **{name: v[track] for name, v in tables.items()})
    if not tracks:
        raise ValueError("No saved 9y replay in this split")
    return tracks


def example(tracks, seed=None, policy=None):
    """Prefer a recovered perception failure. Otherwise show an informative refusal."""
    def score(key):
        group, number, method = key
        record = tracks[key]
        r = record["meta"]
        previous = [tracks.get((group, number, old), {}).get("meta", {}) for old in "AB"]
        lost = [x.get("complete") == "0" and x.get("reason") in GATES for x in previous]
        recovered = (method not in "AB" and any(lost) and r["complete"] == "1"
                     and all(r.get(flag) == "1" for flag in ("physical", "home", "lift")))
        diagnosis = r["complete"] == "0" and r["reason"] in GATES
        return (recovered, recovered and lost[1], recovered and group == "both", diagnosis,
                diagnosis and bool(record["looks"]), bool(record["requests"]), method == "G")
    choices = [k for k in tracks if (seed is None or seed == k[1]) and (not policy or policy == k[2])]
    if not choices:
        raise ValueError("No matching 9y recording")
    return max(choices, key=score)


def inspect(root, seed):
    """Describe even unmatched HOME probes without inventing a motion trace."""
    tables = probe_tables(root)
    rows = {kind: [row for values in table.values() for row in values if int(row["seed"]) == seed]
            for kind, table in tables.items()}
    if not any(rows.values()):
        raise ValueError("No diagnostic record for this seed")
    return dict(mode="9y HOME shadow / teacher audit only", seed=seed, **rows)


def fmt(row, field, digits=2):
    x = row.get(field)
    return "--" if x in (None, "") else f"{float(x):.{digits}f}"


class Player(pitch.Player):
    painted = True
    teacher = None
    packet_note = ""

    def select(self, *args):
        super().select(*args)
        self.request = self.detector = 0
        self.probe = next((i for i, x in enumerate(self.data["blind"]) if x["legacy_first"] == "1"), 0)
        self.packet_note = ""

    @property
    def demo(self):
        return "1234567ZMO890/JQUD;DCCOTIFW-EGLVPHX" + "X`"*len(self.tracks)

    def key(self, k):
        if k in ("8", "9", "0"):
            field, table = {"8": ("request", "requests"), "9": ("probe", "blind"),
                            "0": ("detector", "detect")}[k]
            rows = self.data[table]
            if rows:
                setattr(self, field, (getattr(self, field)+1) % len(rows))
                self.note = ""
            else:
                self.note = f"No {table} recorded"
        elif k == "/":
            self.painted = not self.painted
        elif k == "O":
            self.compare("B" if self.policy != "B" else "G")
        else:
            super().key(k)

    def details(self):
        d, m = self.data, self.data["meta"]
        yield f'{NAMES[self.policy]}  |  {d["job"]}  |  {m["split"]}'
        latest = d["views"][-1] if d["views"] else {}
        yield (f'Run summary    top {m["top"]}   last {latest.get("why", "--")}   '
               f'target {m["select_ok"]}   complete {m["complete"]}   Strict {m["strict_complete"]}')
        for x in d["looks"][:2]:
            yield f'Look {x["status"]}  {x.get("limiting", "")}   bound {fmt(x, "min_mm", 3)} mm'
        if d["requests"]:
            x = d["requests"][self.request]
            detail = "  ".join(f"{name} {fmt(x, name, 3)}" for name in ("offset", "angle", "score") if x.get(name))
            yield (f'[8] {self.request+1}/{len(d["requests"])}   {x["phase"]}   {x["result"]}   '
                   f'{x.get("request", "")}  {detail}')
        if d["choices"]:
            x = d["choices"][self.rank]
            yield (f'[Q] T5 #{x["rank"]}   {x["reason"]}   selected {x["selected"]}'
                   f'   predicted margin {fmt(x, "margin_mm")} mm')
        yield f'Pitch {np.degrees(pitch.angle(d["q"][self.index])):.2f} deg   {self.camera_note}'
        if self.packet_note:
            yield self.packet_note
        if d["blind"]:
            x = d["blind"][self.probe]
            yield (f'[9] HOME shadow {x["candidate"]}   {x["gate"]}   {x.get("blocking_link", "")}'
                   f'   cells +{x["added"]} / -{x["lost"]}   proposed {x["proposed"]}')
            if self.debug:
                top = next((a for a in d["blind"] if a["candidate"] == "top"), {})
                yield (f'GT raw gap {fmt(x, "actual_mm")} mm   arm occlusion '
                       f'cube {fmt(top, "cube_self_occ")}  bin {fmt(top, "bin_self_occ")}')
                if x.get("posthoc"):
                    pose = x["posthoc"]
                    yield (f'Pose only   {pose["status"]}   [{fmt(pose,"minimum_mm",3)}, '
                           f'{fmt(pose,"upper_mm",3)}] mm   contact {fmt(pose,"contact_mm")} mm')
        if d["detect"]:
            x = d["detect"][self.detector]
            yield f'[0] HOME detector {x["method"]}   objects {x.get("count") or "--"}   {fmt(x, "ms")} ms'
            if self.debug:
                yield f'GT cube  IoU {fmt(x, "cube_mask_iou")}   {fmt(x, "cube_error_mm")} mm'
        if self.debug:
            yield "GT cube XYZ m   " + " ".join(f"{v:.4f}" for v in d["cube"][self.index, :3])
            if d["audit_min"]:
                a = d["audit_min"]
                yield f'[;] raw bin distance at {a["link"]}  {fmt(a, "bin_mm")} mm at {fmt(a, "at_s")}s'

    def overlay(self):
        original = pitch.Comparison.overlay(self)
        title = original[0][2].replace("9r-g", "9y")
        left = "\n".join((title, *self.details()))
        hints = ("1-7 A-G   O B/G   M FSM   A/S seed   B group   Y/N outcome   E/G/L/V/P/H stages\n"
                 "8 requests   9 HOME views   0 detector   Q T5   C images   J packet   / masks   U points   D GT\n"
                 "F/T/I/W cameras   K TCP   Space pause   [ ] speed   R reset   X end   Esc close")
        return [(None, 0, left, ""), original[1], (None, 2, hints, "")]


@lru_cache(maxsize=1)
def block(folder, index_sha, payload_sha, manifest_sha, scene):
    """Only one mounted 9u block is retained. unpack verifies payload and individual slab hashes."""
    from phase09_expert_pack import unpack
    index = (folder/"index.json").read_bytes()
    if sha256(index).hexdigest() != index_sha or json.loads(index)["sha256"] != payload_sha:
        raise ValueError("9u receipt mismatch")
    data = dict(unpack(folder))
    manifest = data["manifest.json"]
    meta = json.loads(manifest)
    if (sha256(manifest).hexdigest() != manifest_sha or not meta["complete"]
            or meta["id"] != folder.name or meta["scene"] != scene):
        raise ValueError("9u replay mismatch")
    return data


def pixels(data, cursor, painted, debug):
    """Use the native packet timestamp. Only call foreground 'orphan' where masks were computed."""
    records = [json.loads(x) for x in data["sensor.jsonl"].splitlines()]
    cameras = [x["data"] for x in records if x["kind"] == "camera"]
    if not cameras:
        return None
    observed = {x["data"]["camera"]: x["data"] for x in records if x["kind"] == "observation"}
    first = next((j for j, cam in enumerate(cameras) if cam["index"] in observed), 0)
    cam = cameras[(first+cursor) % len(cameras)]
    i = cam["index"]
    obs = observed.get(i)
    d = data[cam["source"]]
    z, ref, cal = d["top"], d["top_ref"], d["top_cal"]
    h, w = z.shape
    f = h/(2*np.tan(np.deg2rad(cal[-1]/2)))
    y, x = np.indices(z.shape)
    rays = np.stack(((x+.5-w/2)/f, (h/2-y-.5)/f, -np.ones_like(z)), 2) @ cal[3:12].reshape(3, 3).T
    xyz = rays*z[..., None] + cal[:3]
    arm_proxy = (rays[..., 2]*ref + cal[2]) > .06
    fg = (ref-z) > .002
    value = np.clip((.96-z)*2, 0, 1)
    depth = (255*np.stack((value**2, np.sqrt(value), 1-value), 2)).astype(np.uint8)
    objects = obs["prediction"] if obs else []
    if painted:
        depth[arm_proxy] = [66, 93, 174]
        if obs:
            unknown = fg.copy()
            for j, obj in enumerate(objects):
                mask = data[obs["source"]]["mask"+str(j)]
                unknown &= ~mask
                depth[mask] = np.roll([45, 193, 114], j)
                left, top, right, bottom = map(int, obj["bbox"])
                depth[top:bottom, left:left+1] = depth[top:bottom, right-1:right] = [255, 215, 32]
                depth[top:top+1, left:right] = depth[bottom-1:bottom, left:right] = [255, 215, 32]
            depth[unknown] = [255, 50, 40]
    if debug:
        depth[data[f"truth/seg{i}.npz"]["block"]] = [198, 110, 245]
    native = data.get(f"sensor/native{i}.npz", {}).get("top")
    images = [depth] if native is None else [native, depth]
    note = f'Packet {i} @ {cam["step"]/600:.3f}s   ' + ("RGB+D" if native is not None else "Depth only")
    detail = "Masks unavailable"
    if obs:
        detail = f'Orphan {obs["unclassified"]} px    ' + "  ".join(
            f'{x["class_name"]} #{x["object_id"]} {x["confidence"]:.2f} '
            f'({fmt(x, "uncertainty_mm")} mm)' for x in objects)
    return images, xyz[fg][::5][:700], objects, note, detail


def masks(directory, row):
    """Teacher-only HOME comparison for separately mounted probe masks."""
    path = directory/f'{int(row["seed"])}.npz'
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != row["mask_sha256"]:
        raise ValueError("Probe teacher hash mismatch")
    colors = np.array([[199, 99, 245], [47, 180, 208]], np.uint8)
    with np.load(BytesIO(payload), allow_pickle=False) as labels:
        view = np.zeros((*labels["block"].shape, 3), np.uint8)
        for name, color in zip(("block", row["shape"]), colors):
            view[labels[name]] = color
            view[labels[name+"_without_arm"] & ~labels[name]] = [255, 89, 20]
    return view


class Display(pitch.Display):
    def prepare(self, player, ctx):
        player.packet_note = ""
        self.shown = player.track_key
        self.mode = (player.packet, player.debug)
        self.painted = player.painted
        self.points, self.predicted, self.images = [], [], []
        view = None
        if player.root:
            path = player.root/f'{player.data["job"]}-{player.seed}-{player.policy}'
            if (path/"index.json").is_file():
                receipt, = player.data["receipts"]
                data = block(path, receipt["index"], receipt["payload"], receipt["manifest"],
                             player.data["meta"]["scene"])
                view = pixels(data, player.packet, player.painted, player.debug)
        if view:
            self.images, self.points, self.predicted, player.camera_note, player.packet_note = view
        else:
            self.reconstruct(player, ctx)
        if player.debug and player.teacher:
            top = next((r for r in player.data["blind"] if r["candidate"] == "top"), None)
            if top and (player.teacher/f'{player.seed}.npz').is_file():
                self.images = [self.images[0], masks(player.teacher, top)]
                player.packet_note = "GT probe HOME    cube purple / bin cyan / arm occlusion orange"

    def annotate(self, scene, player):
        if (getattr(self, "mode", None) != (player.packet, player.debug)
                or getattr(self, "painted", None) != player.painted):
            # Do not carry teacher drawings into the first frame after debug is turned off.
            self.shown = None
        super().annotate(scene, player)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--policy", choices=list(NAMES))
    cli.add_argument("--blocks", type=Path, help="Optional read-only 9u blocks directory")
    cli.add_argument("--teacher", type=Path, help="Optional yblind_teacher directory (D mode only)")
    cli.add_argument("--development", action="store_true", help="Read y-dev instead of y-final-a,b,c")
    cli.add_argument("--inspect", type=int, metavar="SEED", help="Print HOME diagnostic rows, no replay")
    cli.add_argument("--assets", type=Path, default=pitch.ASSETS)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.inspect is not None:
        print(json.dumps(inspect(DATA, args.inspect), indent=2))
        return
    try:
        tracks = bank(development=args.development)
        key = example(tracks, args.seed, args.policy)
    except ValueError as exc:
        cli.error(str(exc))
    print("paused", key, "recordings", len(tracks), flush=True)
    player = Player(tracks, *key)
    player.root, player.teacher = args.blocks, args.teacher
    pitch.show(player, args.assets, args.check, Display, "9y  |  Perception and active observation")


if __name__ == "__main__":
    main()
