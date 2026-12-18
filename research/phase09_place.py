"""Phase 9l, continuous static cube task. CPU only."""
import sys
from time import perf_counter
import numpy as np

from phase09_lift import h,old,ctl,fb,arm,audit
from phase09_carry_stability import rig
from phase09_carry_plan import Planner
from phase09_carry_check import boxes
from phase09_carry_visibility import hidden_rays
import phase09_carry_bin as bins
import phase09_place_scan as scan


def transfer_plan(t,p,result,seed,method,rec,planner=Planner):
    first,b,packet,target,closed=result
    state=fb.Robot.read(t)
    rec.update(speed0=max(abs(state.velocity)),hidden=hidden_rays(packet,b))
    if rec["hidden"]!=0 or rec["speed0"]>.02:
        return None,None,"obscured_or_moving"
    pl=planner(p,state,closed,target,b,boxes(packet,b))
    path,u,points=pl.generate(method,seed)
    rec.update({"plan_"+key:value for key,value in path.items()})
    if not path["planned"]:
        return pl,None,path["status"]
    # Frozen-time planning. Recheck the final observation before authorizing any motion.
    if not np.array_equal(t.d.qpos[t.qa],state.q) or not np.array_equal(t.d.ctrl[t.ua],state.ctrl):
        return pl,None,"stale"
    rec.update(goal_x=points[-1][0],goal_y=points[-1][1],goal_z=points[-1][2])
    return pl,u,"ready"


def pilot():
    rows=[]
    with rig() as (t,r,p,model):
        for seed in range(2601000,2601004):
            shape=("round_bin","square_bin")[seed%2]
            row,result=bins.session(t,r,p,model,seed,shape,"E")
            rows.append(row)
            print(seed,row["status"],flush=True)
            if not result:
                continue
            pl,u,status=transfer_plan(t,p,result,seed,"B",row)
            row["path_status"]=status
            if u is None:
                continue
            jaw=t.d.qpos[t.qa[5]]
            stop=""
            for cmd in u:
                prev=t.d.ctrl[t.ua].copy()
                for j in range(20):
                    t.d.ctrl[t.ua]=prev+(cmd-prev)*(j+1)/20
                    t.mj.mj_step(t.m,t.d)
                    f,alarm,_=old.sensed(t,True)
                    stop=ctl.monitor(f,alarm,t.d.warning.number.any(),t.d.qpos[t.qa[5]]-jaw)
                    if stop:
                        break
                t.mj.mj_forward(t.m,t.d)
                if stop:
                    break
            row["stop"]=stop
            if stop:
                continue
            state=fb.Robot.read(t)
            tcp,yaw=arm.pose(p,state.q)
            clouds=scan.depths(t,r,seed,1)
            for name,part in (("top",clouds[:1]),("all",clouds)):
                data,b=scan.measure(part,pl.bin)
                row.update({name+"_"+k:v for k,v in data.items()})
            row.update(tilt=np.pi/2-sum(state.q[1:4]),z0=tcp[2])
            for i,tilt in enumerate((0,.08,.16,.24)):
                q=arm.solve(p,state.q,np.r_[pl.bin.center,.0215],yaw,state.q[5],tilt)
                row[f"ik{i}"]=int(q is not None)
                if q is not None:
                    _,c,e,n=pl.boxes(q)
                    row[f"bottom{i}"]=min((c[:-1,2]-e[:-1,2])[pl.mount])
                    row[f"cube{i}"]=c[-1,2]-e[-1,2]
                    row[f"contacts{i}"]=n
            print(seed,row.get("all_seen"),row.get("all_free"),row["tilt"],flush=True)
    h.write("pilot.csv",rows)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="probe":
        from phase09_place_task import probe
        probe()
    elif sys.argv[1] in ("validate","test"):
        from phase09_place_task import compare
        compare(sys.argv[1])
    elif sys.argv[1]=="media":
        from phase09_place_view import main
        main()
    elif sys.argv[1]=="controls":
        from phase09_place_controls import run
        run()
        from phase09_place_controls import regression
        regression()
    elif sys.argv[1]=="surface":
        from phase09_place_surface import main
        main()
