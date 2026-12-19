"""Paired CPU closed loops. All scene-truth diagnostics run after scoring."""
from copy import copy
from dataclasses import replace
from time import sleep
from unittest.mock import patch
import hashlib
import json
from pathlib import Path
import platform
import numpy as np
import torch

from phase09_payload_eval import Task, rig, measure, h, pack, parallel
from phase09_payload_protocol import old, fingerprint
from phase09_payload_motion import clear, forecast, motion
from phase10_routes import Routes
from phase10_routes_paths import compare

REGRESSION = (3304003,3304007,3304017,3304019,3304023,3304027)
PILOT = tuple(range(3630001,3630012,2))


class Survey(Task):
    def transfer(self, t, p, result, seed, method, rec, planner):
        def record(*args):
            obj = planner(*args)
            if not hasattr(self, "first_plan"):
                self.first_plan = obj
            return obj
        return super().transfer(t, p, result, seed, method, rec, record)


class Candidate(Routes, Survey):
    pass


def walls(t, pl, u, track):
    # Independent geometry queries in a data copy. Never integrated or sent to the FSM.
    m, d, b, s = t.m, copy(t.d), pl.bin, pl.state
    q = u[-1]+s.q-s.ctrl
    arrival = replace(s, q=q, ctrl=q+(s.ctrl-s.q))
    path = motion.descent(pl.p, arrival, np.r_[b.center,b.floor+.0183])
    if path is None:
        return
    walls = set(int(i) for i in t.geoms[b.name] if m.geom_size[i, -1] > .003
                and m.geom(i).name not in ("bin_floor","bin_0"))
    base = m.body("base").id
    groups = {}
    for i, j in enumerate(m.geom_bodyid):
        if m.body_rootid[j] != base or not (m.geom_conaffinity[i] or m.geom_contype[i]):
            continue
        body = m.body(j).name
        group = ("gripper" if body in ("gripper","moving_jaw_so101_v1")
                 else "wrist" if "wrist" in body or "camera" in body else "arm")
        groups[i] = group
    assert walls and groups
    pl.link_clear = clear
    for i, cmd in enumerate(path):
        d.qpos[t.qa] = cmd + arrival.q - arrival.ctrl
        t.mj.mj_forward(m, d)
        status, _ = motion.check(pl, b, arrival, np.array([cmd]), "lower")
        if status == "rate":
            # Isolate the geometric veto from the artificial single-frame jump.
            here = replace(arrival, q=d.qpos[t.qa], ctrl=cmd)
            status, _ = motion.check(pl,b,here,np.array([cmd]),"lower")
        row = dict(track=track,frame=i+1,sim_s=(i+1)/30,status=status)
        for name in ("gripper","wrist","arm"):
            pairs = [(t.mj.mj_geomDistance(m,d,g,w,.30,None), m.body(m.geom_bodyid[g]).name)
                     for g,k in groups.items() if k==name for w in walls]
            if pairs:
                gap, near = min(pairs)
                row[name+"_mm"],row[name+"_body"] = 1000*gap,near
        row["contact"] = int(any((c.geom1 in walls and c.geom2 in groups)
                                or (c.geom2 in walls and c.geom1 in groups) for c in d.contact))
        yield row


@torch.inference_mode()
def worker(i):
    torch.set_num_threads(1)
    sleep(.6*i)
    trials, events, decisions, distances, paths, points = [],[],[],[],[],[]
    with rig() as args:
        t = args[0]
        if i == 0:
            runtime = dict(mujoco=t.mj.__version__, python=platform.python_version(),
                           numpy=np.__version__,torch=torch.__version__,dt=t.m.opt.timestep,
                           regression=REGRESSION,development=PILOT,workers=3,
                           source={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in Path(".").glob("phase10_routes*.py")})
            (h.OUT/"runtime.json").write_text(json.dumps(runtime,indent=2))
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in (PILOT+REGRESSION)[i::3]:
                split = "dev" if seed in PILOT else "old"
                with patch.dict(old.START,{"narrow":seed}):
                    square = old.layout("narrow",seed)
                for shape in ("square_bin","round_bin"):
                    scene = replace(square, shape=shape)
                    for label, cls in (("E",Survey),("K",Candidate)):
                        a = cls(args,seed,"E",{},camera)
                        row, ev = measure(a,scene,split+"_"+shape,label)
                        row.update(scene=fingerprint(scene),initial=a.tape.audit.digest,**a.summary)
                        trials.append(row)
                        events.extend(ev)
                        track = row["track"]
                        decisions.extend(dict(track=track, **p) for p in a.plans)
                        if label=="E" and hasattr(a,"first_plan"):
                            pl = a.first_plan
                            pl.link_clear = clear
                            for log,u,pts in compare(pl,seed):
                                item = dict(track=track,**log)
                                if log["planned"]:
                                    item["landing"] = forecast(pl, u)
                                    if log["method"]=="B":
                                        distances.extend(walls(t,pl,u,track))
                                paths.append(item)
                                for j,pt in enumerate(pts):
                                    points.append(dict(track=track,method=log["method"],frame=j+1,
                                                       x=pt[0],y=pt[1],z=pt[2],gap_mm=pt[-1]*1000))
                        print("routes",i,len(trials),"/16",track,row.get("route_result"),flush=True)
                        h.write(f"progress{i}.csv",trials)
    return trials,events,decisions,distances,paths,points


if __name__ == "__main__":
    parallel(worker,("trials","events","decisions","walls","paths","points"))
    pack()
