"""Four small private examples. State events without an action get their own timestamps."""
from pathlib import Path
import json
import cv2
import numpy as np
from phase09_fsm import signature
from phase09_fsm_task import Task
from phase09_place_task import h,rig
from phase09_place_view import demo,film,write_movie,digest


def record(a,rec,tape,key):
    assert tape.steps==len(tape.frames)*20 and tape.frames
    # The original schema is kept verbatim in the archive alongside the extra columns.
    base=demo(a.t,tape,rec)
    source=h.OUT/"demonstration.npz"
    target=h.OUT/(key+".npz")
    n=len(tape.frames)
    with np.load(source,allow_pickle=False) as data:
        extension={k:np.array([f[v] for f in tape.frames]) for k,v in
            dict(fsm_state="fsm",transition_event="event",recovery_reason="reason",
                 retry_count="retry",observation_validity="valid",track_id="target",
                 destination_id="destination",grasp_state="grasp").items()}
        extension.update(task_id=np.full(n,a.c.task),task_completion=(np.arange(n)==n-1)&(rec["end"]=="COMPLETE"),
                         action_validity=np.ones(n,bool),safety_status=np.full(n,"approved"),
                         terminal_state=np.array(rec["end"]),terminal_reason=np.array(rec["reason"]))
        np.savez_compressed(target,**data,**extension)
    with np.load(target,allow_pickle=False) as data:
        assert np.array_equal(data["subcommands"].reshape(-1,6),np.asarray(tape.actions))
        assert np.allclose(np.diff(data["timestamp"]),20*a.t.m.opt.timestep,rtol=0,atol=1e-10)
        assert all(len(data[k])==n for k in extension if not k.startswith("terminal"))
        assert data["terminal_state"].item()==a.events[-1]["state"]
    source.rename(h.OUT/(key+"_base.npz"))
    Path(h.OUT/"demo_labels.csv").rename(h.OUT/(key+"_labels.csv"))
    h.write(key+"_events.csv",a.events)
    return dict(base,sha256=digest(target),terminal=rec["end"],reason=rec["reason"],
                retries=rec["retries"],physical=rec["physical"],strict=rec["strict"],
                home=rec["home"],**signature(tape))


def render(seed):
    data={}
    pair=[]
    with rig() as inputs:
        for key,case,home in (("normal","none",True),("retry","noise",False),
                              ("withheld","unilateral",False),("halt","loss",False)):
            a=Task(*inputs,seed,case)
            rec,tape=a.perform(home)
            data[key]=record(a,rec,tape,key)
            for f in tape.frames:
                f["stage"]=f["fsm"]
            frames=film(a.t,a.r,rec,tape)
            for i,img in enumerate(frames):
                k=min(2*i,len(tape.frames)-1)
                f=tape.frames[k]
                cv2.putText(img,f'{key}   retry {f["retry"]}   {rec["reason"] if k==len(tape.frames)-1 else f["reason"]}',
                            (14,428),cv2.FONT_HERSHEY_SIMPLEX,.52,(70,211,251),1,cv2.LINE_AA)
            if key in ("normal","halt"):
                pair.append(frames)
            if key in ("normal","retry"):
                data[key+"_movie"]=write_movie(key,[frames])
    data["comparison"]=write_movie("comparison",pair)
    (h.OUT/"media.json").write_text(json.dumps(data,indent=2))
