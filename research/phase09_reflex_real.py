"""9r-m. Read only existing joint tables, no video download or re-alignment."""
import json
import numpy as np
from phase09_real_stream import read_rows
from phase09_pair_roll import policy,rig,h


def describe(group,key,values):
    v=np.concatenate(values)
    return dict(group=group,metric=key,count=len(v),mean=float(v.mean()),
                **dict(zip(("min","p01","p10","median","p90","p99","max"),np.percentile(v,[0,1,10,50,90,99,100]))))


def main():
    path,=policy.INPUT.rglob("full_video.json")
    assert policy.digest(path)==policy.models.DATA["video"]
    with np.load(path.with_name("rows.npz"),allow_pickle=False) as f:
        past=set(map(int,f["ep"][f["train"]]))
    assert len(past)==34
    mj,cal,*_=policy.replay.scene(False)
    ends=policy.replay.to_angles(cal,[[0]*6,[0]*5+[50],[0]*5+[100]])[:,5]
    assert np.isclose(ends.mean(),ends[1])
    rows=read_rows()
    groups={"4367":[],"34":[]}
    report=[]
    for k,ep in enumerate(rows["ep"]):
        i,j=rows["starts"][k:k+2]
        q,u=[ends[0]+rows[key][i:j,5].astype(float)*(ends[2]-ends[0])/100 for key in ("q","a")]
        du=np.diff(u)
        move=du<-.001
        begin,end=np.flatnonzero(np.diff(np.r_[False,move,False])).reshape(-1,2).T
        still=np.convolve(np.r_[0,0,(abs(np.diff(q))<.001).astype(int),0],[1,1,1],"valid")[:len(move)]==3
        tail=move[1:]&still[:-1]
        data=dict(error=u-q,abs_error=abs(u-q),command=u,state=q,close=-du[move],
                  close_ms=(end-begin)*1000/30,close_rad=u[begin]-u[end],after_stop=-du[1:][tail],
                  speed=abs(du)*30,acceleration=abs(np.diff(u,2))*900,jerk=abs(np.diff(u,3))*27000)
        for lag in range(9):
            data["lag_"+str(lag)]=abs(q[lag:]-u[:max(0,len(u)-lag)])
        groups["4367"].append(data)
        if ep in past:
            groups["34"].append(data)
        report.append(dict(ep=ep,train34=int(ep in past),frames=j-i,mean_abs_error=np.mean(abs(u-q)),
                           min_target=min(u),closing=move.sum(),after_stop=tail.sum(),
                           closure_rad=-du[move].sum(),extra_rad=-du[1:][tail].sum()))
    assert len(groups["34"])==34
    h.write("runs.csv",report)
    h.write("joint.csv",[describe(group,key,[v[key] for v in sample])
                         for group,sample in groups.items() for key in sample[0]])
    with rig() as args:
        t=args[0]
        m=t.m
        u,v=t.ua[5],t.va[5]
        params=dict(version=mj.__version__,dt=m.opt.timestep,ends=ends,old=sorted(past),
                    ctrl=m.actuator_ctrlrange[u],force=m.actuator_forcerange[u],
                    force_limited=int(m.actuator_forcelimited[u]),gain=m.actuator_gainprm[u],
                    bias=m.actuator_biasprm[u],damping=m.dof_damping[v],armature=m.dof_armature[v],
                    frictionloss=m.dof_frictionloss[v],mass=m.body("block").mass)
        for name,g in [("cube",m.body("block").geomadr[0]),("left",t.pads[0]),("right",t.pads[1])]:
            params[name]=dict(size=m.geom_size[g],friction=m.geom_friction[g],
                              solref=m.geom_solref[g],solimp=m.geom_solimp[g])
        d=mj.MjData(m)
        gap=[]
        for a in np.linspace(*params["ctrl"],101):
            d.qpos[t.qa[5]]=a
            mj.mj_forward(m,d)
            gap.append((a,1000*h.gap_distance(m,d,t.pads)))
        params["gap_mm"]=gap
        (h.OUT/"params.json").write_text(json.dumps(params,default=lambda v:v.tolist(),indent=2))
    print("OK",len(report),ends)


if __name__=="__main__":
    main()
