"""Replay refused plans in an empty scene, using only the frozen RGB-D observations."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import least_squares

import phase09_multi_reach as old
from phase09_multi_reach import h, scenes, select, policy, scene
from phase09_stability import prop

TILTS = (.44, .16)
POLICIES = (("knn","center"), ("ik","center"), ("knn","via"), ("ik","via"),
            ("knn","top"), ("ik","top"))


def view_gate(items, sensor, request):
    target, status = policy.choose(items, request)
    if target is None:
        return None, status
    if any(o.status != "visible" or o.uncertainty_mm is None for o in items):
        return None, "uncertain_scene"
    _, depth, _, ref, _ = sensor
    if np.any((ref-depth > .002) & ~np.logical_or.reduce([o.mask for o in items])):
        return None, "unexplained_depth"
    return target, "ready"


def waypoints(target, level):
    assert level in ("center","via","top")
    low = (target.top if level=="top" else target.position)+[0,0,.05]
    high = (target.position if level=="center" else target.top)+[0,0,.105]
    return high, low


def interpolate(a, b, n):
    t = np.arange(1,n+1)[:,None]/n
    return a+(b-a)*t*t*(3-2*t)


class Planner:
    def __init__(self, empty):
        self.empty = empty
        self.mj, m, _, _, (self.qa, _, self.lo, self.hi) = empty
        self.m = m
        self.pads = [m.geom(n).id for n in ("left_pad","right_pad")]
        self.d = self.mj.MjData(m)
        self.jac = np.zeros((3,m.nv))
        self.dofs = m.jnt_dofadr[m.actuator_trnid[empty[-1][1][:4],0]]
        self.models = None
        self.bank_s = 0.

    def calibrate(self):
        start = perf_counter()
        self.models = [h.bank(self.mj,self.m,self.qa,self.pads,a)[0] for a in TILTS]
        self.bank_s = perf_counter()-start

    def fk(self, q):
        self.d.qpos[self.qa] = [*q,.047,h.obj.OPEN]
        self.mj.mj_forward(self.m,self.d)
        return self.d.geom_xpos[self.pads].mean(0)

    def solve(self, point, k):
        # Independently initialized, bounded IK. Pad midpoint and the same pitch constraint as k-NN.
        def fun(q):
            return np.r_[self.fk(q)-point, .12*(q[1:].sum()-np.pi/2+TILTS[k])]
        def jac(q):
            self.fk(q)
            xyz = np.zeros((3,4))
            for pad in self.pads:
                self.mj.mj_jacGeom(self.m,self.d,self.jac,None,pad)
                xyz += .5*self.jac[:,self.dofs]
            return np.vstack([xyz,[0,.12,.12,.12]])
        lo, hi = self.lo[:4]+.001, self.hi[:4]-.001
        x0 = np.clip([-np.arctan2(point[1],point[0]),-.35,.35,1.25],lo,hi)
        result = least_squares(fun,x0,jac=jac,bounds=(lo,hi),max_nfev=35,gtol=1.e-10)
        if not result.success or np.linalg.norm(result.fun[:3])>.0005 or abs(result.fun[3])>.00025:
            return None
        return result.x

    def plan(self, target, method, level):
        points = waypoints(target,level)
        controls, errors = [], {}
        for k, point in enumerate(points):
            key = ("via","goal")[k]
            if method=="knn":
                bank = self.models[k]
                if bank.kneighbors(point[None])[0].max()>.035:
                    return None, "sparse_"+key, errors
                q = bank.predict(point[None])[0]
            elif method=="ik":
                q = self.solve(point,k)
                if q is None:
                    return None, "ik_"+key, errors
            else:
                raise ValueError(method)
            errors[key+"_fk_mm"] = float(1000*np.linalg.norm(self.fk(q)-point))
            controls.append(np.r_[q,.047,h.obj.OPEN])
        a,b = controls
        cmds = np.vstack([interpolate(h.HOME,a,40),interpolate(a,b,28),np.tile(b,(22,1))])
        if not np.all((self.lo<=cmds) & (cmds<=self.hi)):
            return None, "joint_limit", errors
        return cmds, "ready", errors


def preview(empty, cmds, items):
    """Same AABB test as e82950d. Report the first violating evaluated pose, in mm."""
    mj,m,d,_,(qa,ua,*_) = empty
    scenes.reset(mj,m,d,qa,ua,h.sample(0,"empty"))
    robot = old.robot_ids(m)
    assert len(robot)
    bounds = m.geom_aabb[robot]
    centers = np.stack([o.position[:2] for o in items])
    radii = np.array([np.linalg.norm(o.dimensions[:2])/2+.012 for o in items])
    heights = np.array([o.top[2]+.008 for o in items])
    # mj_step's position-dependent arrays refer to the beginning of the step (single-step integrator).
    def first_hit(step):
        if d.warning.number.any() or d.ncon:
            return dict(status="warning" if d.warning.number.any() else "contact", step=step)
        axes = d.geom_xmat[robot].reshape(-1,3,3)
        xyz = d.geom_xpos[robot]+np.einsum("ijk,ik->ij",axes,bounds[:,:3])
        extent = np.einsum("ijk,ik->ij",abs(axes),bounds[:,3:])
        near = abs(xyz[:,None,:2]-centers)<=extent[:,None,:2]+radii[None,:,None]
        bottom = (xyz[:,2]-extent[:,2])[:,None]
        overlap = near.all(axis=2) & (bottom<=heights)
        if overlap.any():
            i,j = np.argwhere(overlap)[0]
            geom = int(robot[i])
            return dict(status="path", step=step, body=m.body(m.geom_bodyid[geom]).name,
                        geom=m.geom(geom).name or str(geom), lower_mm=1000*bottom[i,0],
                        bound_mm=1000*heights[j], obstacle=items[j].class_name)
        return None
    if (hit:=first_hit(0)):
        return hit
    step = 0
    for u in cmds:
        d.ctrl[ua] = u
        for _ in range(h.obj.SUBSTEPS):
            mj.mj_step(m,d)
            if (hit:=first_hit(step)):
                return hit
            step += 1
    mj.mj_forward(m,d)
    return first_hit(step) or dict(status="clear")


def main():
    result, = h.INPUT.rglob("reach.json")
    prior = json.loads(result.read_text())
    path = result.with_name("reaches.csv")
    assert prior["source"]==h.digest(Path(old.__file__)) and prior["csv"]==h.digest(path)
    with path.open() as f:
        cases = [r for r in csv.DictReader(f) if r["stage"]=="solo" and r["reason"]=="path"]
    assert len(cases)==37
    model = policy.load()
    table = scene.Table()
    planner = Planner(scenes.setup())
    planner.calibrate()
    rows, records = [], []
    with table.mj.Renderer(table.m,height=192,width=256) as renderer:
        for case in cases:
            name, seed = case["request"],int(case["seed"])
            items, sensor, _ = select.observe_sequence(table,renderer,[prop(name,seed)],seed,model,random=False)
            target, status = view_gate(items,sensor,name)
            assert status=="ready", (name,seed,status)
            records.append((name,seed,items,target))
    for method, level in POLICIES:
        group = []
        for name, seed, items, target in records:
            start = perf_counter()
            cmds, status, err = planner.plan(target,method,level)
            ms = 1000*(perf_counter()-start)
            if (method,level)==POLICIES[0]:
                original = old.plan(planner.models,target,planner.lo,planner.hi)
                np.testing.assert_allclose(cmds,original,rtol=0,atol=1.e-12)
            review = preview(planner.empty,cmds,items) if cmds is not None else dict(status=status)
            group.append(dict(name=name, seed=seed, method=method, level=level,
                              height_mm=1000*target.top[2], plan_ms=ms, **err, **review))
        print(method,level,sum(r["status"]=="clear" for r in group),flush=True)
        rows.extend(group)
        if (method,level)==POLICIES[0]:
            assert all(r["status"]=="path" for r in group)
    h.write("clearance.csv",rows)
    output = dict(cases=len(cases), source=h.digest(Path(__file__)), previous=h.digest(path),
                  csv=h.digest(h.OUT/"clearance.csv"), bank_s=planner.bank_s, scipy=scipy.__version__,
                  timestep=planner.m.opt.timestep, integrator=int(planner.m.opt.integrator))
    (h.OUT/"clearance.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
