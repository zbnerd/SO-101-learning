"""Phase 9m. Run in the private 9l CPU environment, in the order in the report."""
import hashlib
import sys
from time import sleep
import numpy as np
from phase09_withdraw import run,rig,parallel,h
from phase09_withdraw_policy import Integrated


def signature(tape):
    def digest(rows):
        return hashlib.sha256(np.asarray(rows,dtype="<f8").tobytes()).hexdigest()
    v=np.array(tape.qvel)
    return dict(commands=len(tape.actions),actions=digest(tape.actions),poses=digest(tape.qpos),
                velocities=digest(v),v30=abs(v).max() if len(v) else 0,
                a30=abs(np.diff(v,axis=0)).max()*30 if len(v)>1 else 0)


def reference(index):
    sleep(index*.65)
    rows=[]
    with rig() as inputs:
        for seed in range(2721000+index,2721030,3):
            row,tape=run(inputs,seed,Integrated())
            rows.append(dict(seed=seed,physical=row["physical"],strict=row["strict"],
                vetted=row["vetted"],end=row["end"],elapsed=row["elapsed"],**signature(tape)))
    return (rows,)



def jobs(index,mode,start,n,home=False):
    from phase09_fsm_task import Task
    sleep(index*.65)
    rows,events,plans,traces=[],[],[],[]
    with rig() as inputs:
        if index==0 and mode in ("test","validation"):
            import json,platform,importlib.metadata as packages
            import cv2
            runtime=dict(python=platform.python_version(),os=platform.platform(),numpy=np.__version__,
                         mujoco=inputs[0].mj.__version__,opencv=cv2.__version__,
                         scipy=packages.version("scipy"),sklearn=packages.version("scikit-learn"),
                         mode=mode,workers=3,substeps=20,hz=30)
            (h.OUT/(mode+"_runtime.json")).write_text(json.dumps(runtime,indent=2))
        for seed in range(start+index,start+n,3):
            a=Task(*inputs,seed)
            a.guard.benchmark=mode=="validation"
            rec,tape=a.perform(home)
            rec.update(signature(tape))
            rows.append(rec)
            events.extend(a.events)
            plans.extend(a.plan_rows)
            traces.extend(a.home_trace)
            print(mode,seed,rec["end"],rec["reason"],rec["physical"],flush=True)
    return rows,events,plans,traces


def regression(index):
    return jobs(index,"regression",2721000,30)


def validation(index):
    return jobs(index,"validation",2801000,6,True)


def test(index):
    return jobs(index,"test",2811000,30,True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="reference":
        parallel(reference,("reference",))
    elif mode in ("regression","validation","test"):
        parallel(dict(regression=regression,validation=validation,test=test)[mode],
                 (mode,mode+"_events",mode+"_plans",mode+"_home"))
    elif mode in ("pilot","fault"):
        from phase09_fsm_fault import pilot,challenge
        parallel(pilot if mode=="pilot" else challenge,(mode,mode+"_events"))
    elif mode=="repeat":
        from phase09_fsm_repeat import check
        observations,increments=check()
        h.write("repeat.csv",observations)
        h.write("increments.csv",increments)
    elif mode=="media":
        from phase09_fsm_media import render
        render(int(sys.argv[2]))
    elif mode=="tracks":
        from phase09_fsm_repeat import diagnostic
        diagnostic()
