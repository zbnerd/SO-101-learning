"""Diagnose unexpected depth returns on a frozen open trajectory. No exclusions by label."""
import numpy as np
from phase09_recovery import Rig, Table, advance, sample, policy, paths, trial, h, prepare, fb, route, geo


def main():
    t,model=Rig(),policy.load()
    t.background=Table()
    t.background.configure(1,False)
    t.background.place([])
    planner=paths.Planner(trial.scenes.setup())
    planner.m.opt.enableflags=t.m.opt.enableflags
    rows=[]
    with t.mj.Renderer(t.m,height=192,width=256) as r, t.mj.Renderer(
            t.background.m,height=192,width=256) as empty:
        t.blank_renderer=empty
        for seed in range(2110000,2110006):
            obs,objects,_,_=prepare(t,r,model,seed,"static")
            if not obs:
                continue
            u,c,_=route(planner,fb.Robot.read(t),objects,geo.proposals(obs))
            if u is None:
                continue
            for f,cmd in enumerate(u):
                if f%6==0:
                    _,orphan,data,refs,_=sample(t,r,model,seed,f)
                    z,cam=data["top"]
                    orig=Table.references(t,r,t.d.qpos[t.qa])["top"]
                    for k,ref in (("copy",orig),("independent",refs["top"])):
                        y,x=np.nonzero(ref-z>.002)
                        xyz=cam.origin+cam.rays(np.c_[x,y])*z[y,x,None]
                        far=np.linalg.norm(xyz[:,:2]-obs.item.position[:2],axis=1)>.5*np.linalg.norm(obs.item.dimensions[:2])+.024
                        row=dict(seed=seed,frame=f,mode=k,count=len(y),far=far.sum(),orphan=orphan,
                            ref_diff=np.max(abs(ref-orig)))
                        if far.any():
                            p=xyz[far]
                            row.update(x=p[:,0].mean(),y=p[:,1].mean(),z=p[:,2].mean(),
                                       low=p[:,2].min(),high=p[:,2].max(),diff=(ref-z)[y[far],x[far]].max())
                            # Render labels after all tests, for diagnosis only.
                            r.enable_segmentation_rendering()
                            r.update_scene(t.d,camera="top",scene_option=t.opts)
                            seg=r.render()
                            r.disable_segmentation_rendering()
                            ids=np.unique(seg[y[far],x[far],0])
                            row["bodies"]="|".join(t.m.body(t.m.geom_bodyid[g]).name if 0<=g<t.m.ngeom
                                                   else "background" for g in ids[:5])
                        rows.append(row)
                assert advance(t,cmd)=="ok"
    h.write("foreground.csv",rows)


if __name__=="__main__":
    main()
