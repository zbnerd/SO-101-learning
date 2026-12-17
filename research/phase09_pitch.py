"""Separate orientation feasibility from the stop objective. Audit visibility offline only."""
import csv
import json
from pathlib import Path

import numpy as np
import phase09_stable_reach as trial
from phase09_stable_reach import h, scene, select, paths, policy, prop


class Planner(paths.Planner):
    """Keep the waypoint at bank zero. Reuse either original pitch for the final pose."""
    def calibrate(self):
        super().calibrate()
        self.banks = tuple(self.models)

    def set_pitch(self, end):
        assert end in (0,1)
        self.end = end
        self.models = (self.banks[0],self.banks[end])

    def solve(self, point, k):
        return super().solve(point,self.end if k==1 else 0)


def pen_visibility(t,renderer,source):
    # Uses prior, immutable decisions. Remove only the arm from rendering, not from collision physics.
    m = t.m
    robot = m.body_rootid[m.geom_bodyid]==m.body("base").id
    group = m.geom_group[robot].copy()
    original = t.opts.geomgroup[5]
    with source.open() as f:
        saved = [r for r in csv.DictReader(f) if r["name"]=="pen" and r["version"]=="candidate"]
    out = []
    for r in saved:
        seed = int(r["seed"])
        t.configure(seed,False)
        t.place([prop("pen",seed)])
        def mask():
            return np.isin(t.capture(renderer,truth=True)[3],t.geoms["pen"])
        seen = mask()
        try:
            m.geom_group[robot] = 5
            t.opts.geomgroup[5] = 0
            clear = mask()
        finally:
            m.geom_group[robot] = group
            t.opts.geomgroup[5] = original
        assert clear.any() and not np.any(seen & ~clear)
        out.append(dict(seed=seed,status=r["status"],visible=int(seen.sum()),full=int(clear.sum()),
                        hidden_pixels=int((clear & ~seen).sum())))
    h.write("pen_visibility.csv",out)


def lock(rows):
    def rank(pair):
        subset = [x for x in rows if (x["method"],x["bank"])==pair and x["status"]=="clear"]
        errors = [x["goal_fk_mm"] for x in subset]
        return sum(e<=5 for e in errors),len(errors),-np.median(errors) if errors else -np.inf
    best = max([(m,b) for m in ("knn","ik") for b in (1,0)],key=rank)
    return best if rank(best)[0]>=9 else None


def main():
    prior, = h.INPUT.rglob("stable_reach.json")
    meta = json.loads(prior.read_text())
    cases = prior.with_name("stable_reach.csv")
    assert meta["source"]==h.digest(Path(trial.__file__)) and meta["test"]==h.digest(cases)
    model,t = policy.load(),scene.Table()
    planner = Planner(trial.scenes.setup())
    planner.calibrate()
    rows,trace = [],[]
    with t.mj.Renderer(t.m,height=192,width=256) as renderer:
        pen_visibility(t,renderer,cases)
        selected = None
        for split in ("validation","test"):
            if split=="validation":
                configs = [(m,b) for m in ("knn","ik") for b in (1,0)]
                runs = range(1080000,1080010)
            else:
                if not selected:
                    break
                configs = list(dict.fromkeys([("knn",1),selected]))
                runs = range(1090000,1090020)
            for seed in runs:
                layout = [prop("bottle",seed)]
                items,sensor,ms = select.observe_sequence(t,renderer,layout,seed,model,random=False)
                for method,bank in configs:
                    planner.set_pitch(bank)
                    u,pos,status = trial.review(planner,items,sensor,"bottle",method,"final")
                    row = dict(split=split,seed=seed,method=method,bank=bank,pitch=paths.TILTS[bank],**status)
                    if split=="test":
                        row.update(command=int(u is not None),success=0,wrong=0,collision=0,center_success=0)
                        if u is not None:
                            # Identical reset for both methods. No scoring state is passed back to the planner.
                            t.configure(seed,False)
                            t.place(layout)
                            result,log = trial.score(t,u,"bottle",pos,seed,"final")
                            row.update(result)
                            trace.extend(dict(method=method,bank=bank,**r) for r in log)
                    rows.append(row)
            if split=="validation":
                selected = lock(rows)
                print("locked",selected,flush=True)
    h.write("pitch.csv",rows)
    if trace:
        h.write("pitch_motion.csv",trace)
    summary = dict(source=h.digest(Path(__file__)),previous=h.digest(prior),selected=selected,
                   csv=h.digest(h.OUT/"pitch.csv"),visibility=h.digest(h.OUT/"pen_visibility.csv"),
                   frames=len(trace))
    (h.OUT/"pitch.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
