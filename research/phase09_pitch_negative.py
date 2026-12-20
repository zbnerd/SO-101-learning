"""Dispatch-free perception, association and force-monitor controls."""
from types import SimpleNamespace
import numpy as np
from phase09_watch import match
from phase09_lift_control import monitor
from phase09_fsm_core import Stop,Supervisor,TTL


def negative_checks():
    def cube(i,x,stamp=0.,color=(.95,.1,.1)):
        item=SimpleNamespace(position=np.array([x,.15,.014]),class_id=1,dimensions=np.full(3,.028),
                top=np.array([x,.15,.028]),status="visible",confirmed=True,object_id=i,streak=3)
        return SimpleNamespace(item=item,color=np.array(color),stamp=stamp)
    rows=[]
    def log(case,component,response,expected):
        rows.append(dict(case=case,component=component,response=response,expected=expected,
                         passed=int(response==expected),issued=0))
    prior=[cube(1,.18)]
    for name,objs,response in [
        ("control",[cube(8,.18,.03)],"ok"),
        ("moved",[cube(8,.22,.03)],"ambiguous"),
        ("delayed",[cube(8,.18,-1.)],"unconfirmed"),
        ("wrong_color",[cube(8,.18,.03,(.1,.9,.1))],"ambiguous"),
        ("absent",[],"scene_change")]:
        log(name,"match",match(prior,objs,0),response)
    pair=[cube(2,.18,.03),cube(1,.22,.03)]
    reply=match(prior+[cube(2,.22)],pair,0)
    log("id_swap","match",reply if [x.item.object_id for x in pair]==[1,2] else "swap","ok")
    log("ambiguous_return","match",match(prior+[cube(2,.22)],pair,0,lost=True),"uncertain_return")
    for name,forces,offset,why in [("hold",[1.,1.],0.,""),("slip",[1.,1.],.021,"suspect_slip"),
               ("loss",[0.,0.],0.,"grip_loss"),("one",[0.,1.],0.,"unilateral"),
               ("load",[1.,12.01],0.,"excessive_force")]:
        log(name,"monitor",monitor(forces,False,False,offset),why)
    s=Supervisor(-np.ones(6),np.ones(6))
    robot=tuple(np.zeros(6) for _ in range(3))
    c=SimpleNamespace(cancelled=False,state="APPROACH",stamp=0.,observation={"frame":1},robot=robot)
    try:
        s.approve(c,[np.zeros(6)],False,TTL+.001,robot)
    except Stop as e:
        log("expired","supervisor",str(e),"stale")
    else:
        log("expired","supervisor","approved","stale")
    return rows
