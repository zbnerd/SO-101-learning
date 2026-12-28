"""Observation only. Reorder already corroborated camera views at HOME, before target selection."""
from copy import copy
from dataclasses import replace
from time import perf_counter
from unittest.mock import patch

import numpy as np

from phase110_data import cloud, take
from phase110_predict import HOME
from phase109_shadepair import Pair
from phase109_shade import same_bin, frozen
from phase109_firstgate import check
from phase109_shell import certified
from phase09_gates_control import aligned, view, Stop, VETO
from phase09_pitch_search import Adaptive
from phase09_scene_view import cloud as foreground


def side_cloud(t,r,seed):
    """Fixed 10.10 oblique camera, robot and empty reference at the current sensor time."""
    r.enable_depth_rendering()
    try:
        obs = take(t,r,copy(t.d),1)
        blank = copy(t.blank)
        blank.qpos[t.qa] = t.d.qpos[t.qa]
        t.mj.mj_forward(t.m,blank)
        ref = take(t,r,blank,1)[0]
    finally:
        r.disable_depth_rendering()
    if not all(np.isfinite(z).all() and z.min()>0 for z in (ref,obs[0])):
        raise Stop('camera_invalid')
    noise = np.random.default_rng([seed,0,91,110]).normal(0,.00015,ref.shape)
    return cloud(obs,ref,noise)


def points(packet):
    (z,c),ref = packet[0]['top'],packet[1]['top']
    if not np.isfinite(ref).all() or ref.shape!=z.shape:
        raise Stop('camera_invalid')
    return foreground((None,z,None,ref,c))


def count(points,center):
    # Existing 10.9 block surface band and exclusion disc. Used only to rank views.
    return int(((abs(points[:,2]-.028)<.003)&
                (np.linalg.norm(points[:,:2]-center,axis=1)>.117)).sum())


def utility(pixels,top,dual):
    if not (0<=top<=1 and 0<=dual<=1):
        raise ValueError('invalid sensor scores')
    return pixels*(1-abs(top-dual))


class Camera(Pair):
    models = None
    method = None

    def route_view(self,original,packs):
        packet,(b,status) = original
        if (self.tape.steps or self.sim or self.looks or self.s.latched or self.conflict
                or status!='clear' or b is None or not certified(b)
                or check(b,0.)['status']!='continue_checks' or not aligned(packet)
                or not packs or packet is not packs['top'][0]
                or any(v[1][1] in VETO for v in packs.values())):
            return original
        state = tuple(x.copy() for x in self.robot()[:3])
        if not np.allclose(state[0],HOME,atol=1e-6,rtol=0):
            return original
        valid = {}
        for k,(photo,(other,why),*_) in packs.items():
            if why!='clear':
                continue
            if (not aligned(photo,view.CAMERAS[k]) or not same_bin(b,other)
                    or check(other,0.)['status']!='continue_checks'):
                return original
            valid[k] = points(photo)
        if 'top' not in valid or len(valid)<2:
            return original
        begin = perf_counter()
        learned = self.method=='learned'
        if learned:
            pan = self.models['pan'](state[0],valid['top'])
            center = np.array(pan['center_m'])
            side = side_cloud(self.t,self.r,self.seed)
            if not np.isfinite(center).all() or not len(side):
                raise Stop('camera_invalid')
        else:
            center = b.center
        scores = {}
        for k,p in valid.items():
            pixels = count(p,center)
            top = dual = 0.
            if learned:
                top = self.models['top'](state[0],p,goal=b.center)['occupied']
                dual = self.models['dual'](state[0],p,side,b.center)['occupied']
            scores[k] = utility(pixels,top,dual)
            self.record('view_score',camera=k,pixels=pixels,utility=scores[k],center_x=center[0],
                        center_y=center[1],p_top=top if learned else '',p_dual=dual if learned else '')
        key = max(scores,key=scores.get)
        frozen(self,0,state)
        self.record('view_pick',camera=key,wall_ms=(perf_counter()-begin)*1000,
                    changed=int(key!='top'),candidates=len(valid),policy=self.method)
        if key=='top':
            return original
        photo,(other,_) = packs[key][:2]
        # Retain both sensor readings, the larger uncertainty and all original downstream gates.
        updated = replace(other,uncertainty=max(b.uncertainty,other.uncertainty))
        if check(updated,0.)['status']!='continue_checks':
            raise Stop('camera_shoulder')
        self.stack.enter_context(view.shift(self.t,view.CAMERAS[key]))
        self.views[-1].update(selected=key)
        return photo,(updated,'clear')

    def hooks(self,stack):
        super().hooks(stack)
        original = Adaptive.sense
        acquire = view.acquire
        done = False

        def choose(agent,t,r,seed,frame):
            nonlocal done
            if done or agent is not self or self.c.state!='OBSERVE':
                return original(agent,t,r,seed,frame)
            done = True
            first = {}
            def keep(*args,**kwargs):
                packs = acquire(*args,**kwargs)
                if not first and tuple(packs)==tuple(view.SETS['TSS']):
                    first.update(packs)
                return packs
            with patch.object(view,'acquire',keep):
                answer = original(agent,t,r,seed,frame)
            return self.route_view(answer,first)
        stack.enter_context(patch.object(Adaptive,'sense',choose))
