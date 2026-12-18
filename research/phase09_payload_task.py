"""No object truth. Role-aware sensing, unchanged physical checks, optional delegation."""
from time import perf_counter
from unittest.mock import patch
import numpy as np

import phase09_goal_bc as bc
import phase09_place_task as task
import phase09_place as place
from phase09_sight_task import Sight,Stop,view
from phase09_range import identity, Record,fb
from phase09_lift import arm,old,ctl
from phase09_goal_history import replace_history
from phase09_payload_data import sample
from phase09_payload_fit import policy
from phase09_payload_cloud import decide,held,screen
from phase09_payload_motion import forecast,clear

fuse = view.fuse


def state_hash(t):
    return identity(np.r_[t.d.qpos[t.qa],t.d.qvel[t.va],t.d.ctrl[t.ua]])


class Task(Sight):
    def __init__(self,args,seed,kind,models,camera):
        super().__init__(args,seed,"A" if kind=="A" else "E")
        self.variant = kind
        self.enhance = kind not in "AB"
        self.roles = kind not in "ABC"
        self.planning = kind not in "ABCD"
        self.models = models
        self.diagnostics = {}
        self.summary = {}
        self.scene = {}
        if kind=="F":
            self.connect("jaw","act",models["act"],camera,models["noise"])
            self.tape = Record(self.t,self)

    def grasp_segment(self,stage,goal,z,count,log):
        if stage in bc.LENGTH:
            self.summary[stage+"_state"] = state_hash(self.t)
            self.summary[stage+"_prefix"] = identity(np.array(self.tape.actions))
        if stage not in bc.LENGTH or self.variant not in ("G","H"):
            return super().grasp_segment(stage,goal,z,count,log)
        x,state = sample(self,stage,goal)
        if stage=="close":
            self.before_close,self.close_index = self.summary["close_prefix"],self.tape.steps
        if self.variant=="H":
            if stage=="close":
                x = replace_history(x,self.models["history"])
            u = bc.predict(self.models["goal"],x).reshape(50,6)[:bc.LENGTH[stage]]+state.ctrl
        else:
            u = policy(self.p,x,state.ctrl,self.models["model"])
        why = arm.preview(self.p,state,u,goal,stage=="close")
        if why!="clear":
            raise Stop(stage+"_"+why)
        self.authorize(u,False)
        return old.execute(self.t,u,stage,log)

    def combine(self,packs,keys):
        chosen,log = fuse(packs,keys)
        if not chosen:
            return chosen,log
        if self.c.state=="VERIFY_DESTINATION":
            self.views = packs
            self.chosen = log["selected"]
        # In the clear, prefer the calibrated top camera for the cube detector.
        # Retain the pooled destination, its uncertainty and every veto.
        if self.roles and packs["top"][1][1]=="clear":
            b = chosen[1][0]
            if view.hidden_rays(packs["top"][0],b)==0:
                log.update(selected="top")
                chosen = packs["top"][0],chosen[1]
        return chosen,log

    def perform(self,home=False):
        with patch.object(view,"fuse",self.combine),patch.object(task,"transfer_plan",self.transfer):
            return super().perform(home)

    def transfer(self,t,p,result,seed,method,rec,planner):
        first,b,packet,target,closed = result
        state = fb.Robot.read(t)
        if self.variant=="A":
            return place.transfer_plan(t,p,result,seed,method,rec,planner)
        # Calibrated kinematic reconstruction does not plan or authorize a motion.
        tic = perf_counter()
        probe = place.Planner(p,state,closed,target,b,[])
        estimate = held(probe)
        ok = (self.c.grasp=="bilateral_candidate" and not ctl.monitor(
              self.tape.last_force,False,False,state.q[5]-self.jaw))
        checks = {k:screen(x[0],b,estimate,ok) for k,x in self.views.items()}
        key = self.readings[-1]["selected"]
        reason,boxes = decide(checks,key,self.roles)
        log = self.summary
        log.update(original_view=self.chosen,view=key,filter_gate=reason,
                   filter_ms=1000*(perf_counter()-tic))
        for k,v in checks.items():
            if v is None:
                continue
            log.update({k+"_raw":len(v["raw"]),k+"_kept":len(v["kept"]),k+"_unknown":v["px"]})
            self.scene[k] = (self.views[k][0],v)
        if self.enhance and reason!="clear":
            return None,None,reason
        if not self.enhance:
            out = place.transfer_plan(t,p,result,seed,method,rec,planner)
        else:
            with patch.object(place,"boxes",return_value=boxes):
                out = place.transfer_plan(t,p,result,seed,method,rec,planner)
        pl,u,why = out
        if pl is not None:
            _,low,_,_,_ = pl.inspect(state.q)
            log.update(start_mm=1000*low,min_mm=rec.get("plan_clear_mm"))
        if self.planning and u is not None:
            pl.link_clear = clear
            tic = perf_counter()
            verdict = forecast(pl,u)
            log.update(primary=verdict)
            if verdict=="lower_link":
                # Square payload. Rebuild the entire guarded route before dispatch.
                for angle in (.45,-.45,np.pi/2):
                    def rotated(*a):
                        choice = planner(*a)
                        choice.yaw += angle
                        choice.link_clear = clear
                        return choice
                    with patch.object(place,"boxes",return_value=boxes):
                        other,v,status = place.transfer_plan(t,p,result,seed,method,rec,rotated)
                    self.plans.append(dict(method="forecast",yaw_offset=angle,status=status))
                    if v is not None:
                        trial = forecast(other,v)
                        self.plans[-1]["forecast"] = trial
                        if trial=="clear":
                            pl,u,out = other,v,(other,v,status)
                            log.update(yaw_offset=angle,min_mm=rec.get("plan_clear_mm"))
                            verdict = trial
                            break
            log.update(forecast=verdict,forecast_ms=1000*(perf_counter()-tic))
            if verdict!="clear":
                return pl,None,"forecast_"+verdict
        if self.enhance and u is not None:
            if (not np.array_equal(state.velocity,t.d.qvel[t.va]) or
                not np.array_equal(state.q,t.d.qpos[t.qa]) or not np.array_equal(state.ctrl,t.d.ctrl[t.ua])
                or ctl.monitor(self.tape.last_force,False,False,t.d.qpos[t.qa[5]]-self.jaw)):
                return pl,None,"stale"
        return out
