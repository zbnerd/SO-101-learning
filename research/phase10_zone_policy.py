"""Observation policies in front of the unchanged target, T5 and servo checks."""
from time import perf_counter
from unittest.mock import patch
import numpy as np
from phase09_pitch_xcontrol import chain
import torch
from phase09_gates_control import view, aligned, Stop, VETO, cam, bins
from phase09_pitch_xbounds import trusted
from phase10_aff_views import OFFSETS, describe
from phase10_aff_live import active
from phase10_zone_control import Guided
import phase10_zone_views as side
from phase10_zone_search import contingent


def agree(first,other):
    return (first is not None and other is not None and trusted(first) and trusted(other)
            and bins.consistent(first,other) and np.linalg.norm(first.center-other.center)<=.004)


class Policy(Guided):
    previous=None

    def hooks(self,stack):
        super().hooks(stack)
        if self.experiment not in 'FHI':
            return
        # Only forecasts can change here. The live 9y planner already retries B with D
        # from the actually measured grasp under the existing safety supervisor.
        create=chain.MultiStart
        self.detours=0
        def guided(*args):
            planner=create(*args)
            original=planner.generate
            def generate(method,seed,rise=0):
                result=original(method,seed,rise)
                info,u,_=result
                if method!='B' or info['status']!='envelope' or u is None or not self.forecast:
                    return result
                def inspect(q):
                    _,gap,alarm,_,_=planner.inspect(q)
                    return float(gap)*1000 if not alarm and np.isfinite(gap) else None
                first=inspect(planner.state.q)
                last=inspect(planner.state.q+(u[-1]-planner.state.ctrl))
                why=('start' if first is None or first<=0 else
                     'goal' if last is None or last<=0 else 'interior')
                self.note('transport_envelope',why,start_mm=first,goal_mm=last,
                          worst_mm=info.get('clear_mm'),proposal=self.detours)
                if why=='interior' and self.detours<4:
                    self.detours+=1
                    # Same joint endpoint and attached-payload model. No new allowance.
                    alt=original('D',803+self.detours,rise)
                    self.note('transport_rrt',alt[0]['status'],proposal=self.detours,
                              forecast_only=1,planned=int(alt[0]['planned']),ms=alt[0]['plan_ms'])
                    if alt[0]['planned']:
                        return alt
                return result
            planner.generate=generate
            return planner
        stack.enter_context(patch.object(chain,'MultiStart',guided))

    def sense(self,t,r,s,frame):
        if self.experiment!='B' or self.c.state!='OBSERVE':
            return super().sense(t,r,s,frame)
        start=perf_counter()
        result,trace=active(t,r,self.model,s,self.previous)
        self.note('policy_E',result['result'],path=result['sequence'],requests=result['requests'])
        if result['result']!='confirmed' or not trace:
            raise Stop('observation_'+result['result'])
        sel=trace[-1]['selected']
        if sel not in OFFSETS:
            raise Stop('unregistered_camera')
        dy=OFFSETS[sel]
        self.stack.enter_context(view.shift(t,dy))
        pkt,(b,status)=view.observe(t,r,s,frame+100)
        if (not aligned(pkt,dy) or status!='clear' or b is None or not trusted(b)
                or b.name!=trace[-1]['bin_class'] or np.linalg.norm(b.center-trace[-1]['bin_xy'])>.004):
            raise Stop('observation_unverified')
        self.views.append(dict(top='policy_E',selected=sel,why=status,frame=frame+100,
            sim_s=self.sim,ms=1000*(perf_counter()-start),uncertainty_mm=1000*b.uncertainty))
        return pkt,(b,status)

    def virtual(self,t,r,s,f):
        result=super().virtual(t,r,s,f)
        if result is not None or self.experiment not in 'FHI' or self.s.latched or self.sim!=0:
            return result
        # No moving links. Seek agreement from two new independently calibrated viewpoints.
        start=perf_counter()
        pkt,(_,code)=view.observe(t,r,s,110)
        if code in VETO or not aligned(pkt):
            raise Stop('calibration_or_conflict')
        x=torch.tensor(describe(self.robot(),pkt,code))
        with torch.inference_mode():
            prob=self.models['station'](x).sigmoid().numpy()
        evidence=[]
        def request(j):
            with side.fixed(t,*side.OFFSETS[j]):
                packet,(b,status),_,_,_=side.observe(t,r,s,j,120+j)
                if status in VETO or status=='calibration':
                    return 'conflict'
                if b is None or not trusted(b):
                    return 'unobserved'
                if evidence and not agree(b,evidence[0][1]):
                    return 'conflict'
                obj,items,why=cam.servo.initial(t,r,self.model,s,'block')
                if obj is None or len(items)!=2 or not any(o.class_name==b.name for o in items):
                    return 'target_scene'
                center=obj.item.position.copy()
                if evidence and np.linalg.norm(center-evidence[0][2])>.004:
                    return 'conflict'
                evidence.append((j,b,center))
                return 'confirmed' if len(evidence)>=2 else 'next'
        for node in contingent(range(4),prob,[.1]*4,request):
            self.note('camera_search',node['reason'],p=float(prob[node['action']]),
                      node=node['node'],parent_node=node['parent'],cost=node['cost'],action=node['action'])
            if node['reason']=='conflict':
                raise Stop('calibration_or_conflict')
        if len(evidence)<2:
            return None
        j,b,_=evidence[-1]
        self.stack.enter_context(side.fixed(t,*side.OFFSETS[j]))
        pkt,(fresh,status),cloud,_,_=side.observe(t,r,s,j,130)
        if status!='clear' or not agree(fresh,b):
            raise Stop('observation_unverified')
        self.views.append(dict(top='blind_zone',selected='station'+str(j),why=status,frame=130,
            sim_s=self.sim,ms=1000*(perf_counter()-start),points=len(cloud),uncertainty_mm=1000*fresh.uncertainty))
        return pkt,(fresh,status)
