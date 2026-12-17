"""Kaggle CPU. Empty jaw calibration, FK and descent feasibility. No cube in this trial."""
import json
import numpy as np
from scipy.optimize import least_squares

from phase09_recovery import geo, h, paths, trial


def pose(p, q):
    p.d.qpos[p.qa] = q
    p.mj.mj_forward(p.m, p.d)
    return geo.pad_pose(p.d, p.pads)


def solve(p, start, xyz, yaw, jaw, tilt):
    # Constrain the 3D midpoint, projected closing axis and pitch, leaving aperture prescribed.
    def residual(x):
        tcp, angle = pose(p, np.r_[x, jaw])
        return np.r_[tcp-xyz, .07*geo.wrap(angle-yaw), .10*(sum(x[1:4])-np.pi/2+tilt)]
    low, high = p.lo[:5]+.001, p.hi[:5]-.001
    sol = least_squares(residual, np.clip(start[:5],low,high), bounds=(low,high),
                        gtol=1e-10, max_nfev=24)
    e = residual(sol.x)
    if np.linalg.norm(e[:3]) > .0005 or abs(e[3:]).max() > .0005:
        return None
    return np.r_[sol.x, jaw]


def main():
    p = paths.Planner(trial.scenes.setup())
    m, d = p.m, p.d
    print("MuJoCo", p.mj.__version__, flush=True)
    rows = []
    ua = p.empty[-1][1]
    paths.scenes.reset(p.mj,m,d,p.qa,ua,h.sample(0,"empty"))
    for rad in np.linspace(0,.48,49):
        q = h.HOME.copy()
        q[5] = rad
        pose(p,q)
        nominal = h.gap_distance(m,d,p.pads)
        d.ctrl[ua] = q
        # Drive the same arm and pads without the target; measure residual servo error.
        d.qvel[:] = 0
        p.mj.mj_step(m,d,nstep=30*h.obj.SUBSTEPS)
        p.mj.mj_forward(m,d)
        rows.append(dict(command=rad, measured=d.qpos[p.qa[5]], nominal_mm=1000*nominal,
                         measured_mm=1000*h.gap_distance(m,d,p.pads), contacts=d.ncon))
    h.write("aperture.csv",rows)
    rows=[]
    corners=[]
    for yaw in (0.,np.pi/2):
        for tilt in (.16,.08,0.):
            q = np.array([-.70,-.35,.35,1.25,-.81 if not yaw else .76,.48])
            for z in (78,60,45,32,24,20,18,16,14):
                goal=np.array([.177,.150,z*.001])
                u=solve(p,q,goal,yaw,.48,tilt)
                row=dict(yaw=yaw,tilt=tilt,z_mm=z,ik=int(u is not None),contacts=None,
                         error_mm=None,roll=None,table_mm=None,delta_x=None,delta_y=None,delta_z=None)
                if u is not None:
                    q=u
                    xyz,ang=pose(p,q)
                    tab=m.geom("table").id
                    clearance=min(p.mj.mj_geomDistance(m,d,int(g),tab,.1,None) for g in
                                  paths.old.robot_ids(m) if m.geom_bodyid[g] in
                                  (m.body("gripper").id,m.body("moving_jaw_so101_v1").id))
                    row.update(contacts=d.ncon,error_mm=1000*np.linalg.norm(xyz-goal),
                               roll=q[4],table_mm=clearance*1000)
                    if z==20:
                        for rad in (.48,.40,.33,.30,.26,.23):
                            pose(p,np.r_[q[:5],rad])
                            for j,g in enumerate(p.pads):
                                axis=np.r_[geo.direction(yaw),0]
                                center=d.geom_xpos[g]-goal
                                rot=d.geom_xmat[g].reshape(3,3)
                                extent=abs(axis@rot)@m.geom_size[g]
                                corners.append(dict(yaw=yaw,tilt=tilt,jaw=rad,side=j,
                                    along_mm=1000*center@axis,span_mm=1000*extent,
                                    z_mm=1000*d.geom_xpos[g,2],
                                    bottom_mm=1000*(d.geom_xpos[g,2]-abs(rot[2])@m.geom_size[g])))
                    mid,_=pose(p,np.r_[q[:5],.30])
                    row.update(zip(("delta_x","delta_y","delta_z"),1000*(mid-xyz)))
                rows.append(row)
    h.write("ik_levels.csv",rows)
    h.write("pads.csv",corners)
    (h.OUT/"jaw.json").write_text(json.dumps(dict(mujoco=p.mj.__version__,numpy=np.__version__,
        ctrl=m.actuator_ctrlrange[ua].tolist(), actuator_limit=m.actuator_forcerange[ua].tolist(),
        pad_names=[m.geom(g).name for g in p.pads],table_id=m.geom("table").id,
        steps=h.obj.SUBSTEPS,dt=m.opt.timestep),indent=2))


if __name__=="__main__":
    main()
