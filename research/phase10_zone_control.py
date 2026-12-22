"""Experimental OBSERVE recovery only. All normal 9yG, T5 and supervisor code stays intact."""
from time import perf_counter
from unittest.mock import patch
import numpy as np

from phase09_pitch_ycontrol import Observer
from phase09_gates_control import motion, view, aligned, VETO, Stop
from phase10_zone_map import support,grids,rays
from phase10_zone_graph import graph,links_from_robot,candidate
from phase10_aff_views import describe


def evidence(t,r,seed,packet):
    if not aligned(packet):
        raise Stop('calibration')
    packets=[packet]
    codes=[]
    for j,dy in enumerate((-.17,.17,0.)):
        with view.shift(t,dy):
            fresh,(_,status)=view.observe(t,r,seed,1+j)
            if not aligned(fresh,dy) or status in VETO:
                raise Stop('calibration_or_conflict')
            packets.append(fresh)
            codes.append(status)
    clouds=[view.points(p)[0] for p in packets]
    # Every view must independently meet the old rim/height requirements.
    for p in packets:
        motion.envelope(p)
    try:
        bound=support(clouds)
    except ValueError as exc:
        raise Stop(str(exc)) from exc
    return packets,clouds,bound,codes


def query(a,packets,clouds):
    from phase10_zone_search import Query,points
    inputs=[np.r_[c.origin,c.rotation.ravel(),c.fovy] for d,c in (p[0]['top'] for p in packets[:3])]
    robot=a.robot()
    occ=grids([rays(x) for x in packets])
    nodes=graph(links_from_robot(a.t),np.concatenate(robot),clouds[:3],inputs,(occ['voxel']==-1).mean())
    return Query(describe(robot,packets[0],a.views[-1]['top']),nodes,points(clouds[:3]),
                 robot[2],view.choose(packets[0],(-1.4,1.4)))


class Guided(Observer):
    """A=G, C=multi-view shape support. Other arms change proposal/ranking only."""
    models=None

    def configure(self,key):
        super().configure('G')
        self.experiment=key
        self.probes=[]
        self.search=[]
        self.seen=set()
        self.dispatch_from=None

    def options(self,state,angle,packets,clouds):
        if self.experiment=='C':
            return [(0,0,0.,motion.yaw_path(state,angle),None)]
        from phase10_zone_search import propose, paths, budgeted, evaluate
        ctx=query(self,packets,clouds)
        kind={'D':'fixed','E':'conditional','F':'fixed','G':'conditional',
              'H':'graph_diffusion','I':'graph_diffusion'}[self.experiment]
        deltas=propose(kind,ctx,4,803,self.models.get(kind))
        choices=[u for u in paths(ctx,state,motion,kind,deltas) if u is not None]
        if not choices:
            return []
        learned=self.experiment in 'DFHI'
        predictions=[None]*len(choices)
        if learned:
            score=self.models['geometry' if self.experiment=='F' else 'sage']
            predictions=evaluate(score,ctx,choices,[candidate(self.p.empty,u[-1]) for u in choices])
        options=[dict(delta=u[-1,:5]-state.ctrl[:5],seconds=len(u)/30,prediction=p)
                 for u,p in zip(choices,predictions)]
        return [(rank,j,cost,choices[j],predictions[j])
                for rank,j,cost in budgeted(options,learned,4,self.seen)]

    def look(self,a,angle,packet):
        try:
            return super().look(a,angle,packet)
        except Stop as failure:
            reason=str(failure)
            if (reason not in ('blind_zone','blind_sweep') or self.sim!=0 or self.s.latched
                    or self.c.state!='OBSERVE' or self.search):
                raise
            tic=perf_counter()
            state=motion.fb.Robot.read(self.t)
            try:
                packets,clouds,bound,status=evidence(self.t,self.r,self.seed,packet)
            except Stop as e:
                self.note('occupancy','stop',cause=str(e))
                if str(e) in ('calibration','calibration_or_conflict','extent_mismatch','unknown_height'):
                    raise
                raise failure
            refined=self.experiment in 'CGI'
            chosen=bound if refined else motion.envelope(packet)
            self.tape.db.arrays('plans','zone_envelope',axes=chosen[0],support=chosen[1])
            self.note('occupancy',reason,refined=refined,views=status,ms=1000*(perf_counter()-tic))
            for rank,j,cost,u,p in self.options(state,angle,packets,clouds):
                record=dict(node=len(self.search),parent_node=-1,source=reason,rank=rank,index=j,cost=cost,
                            q_end=u[-1].tolist(),p_gate=None if p is None else float(p[0]),
                            p_observe=None if p is None else float(p[1]),issued=0)
                self.search.append(record)
                self.seen.add(tuple(np.rint((u[-1,:5]-state.ctrl[:5])*1000)))
                self.tape.db.arrays('plans',f'zone_path_{rank}',commands=u)
                with patch.object(motion,'envelope',lambda pkt:chosen):
                    gate=motion.preview(self.p,state,u,record,packet)
                record['gate']=gate
                self.note('proposal',gate,**record)
                if gate=='blind_zone':
                    # Start is common to every alternative, including the rejected endpoints.
                    break
                if gate!='clear':
                    continue
                if not all(np.array_equal(x,y) for x,y in zip(
                        (state.q,state.velocity,state.ctrl),self.robot()[:3])):
                    raise Stop('look_stale')
                # Recompute measurement support at the same state. A prediction is never an approval.
                _,_,again,_=evidence(self.t,self.r,self.seed,packet)
                if not np.array_equal(bound[1],again[1]):
                    raise Stop('look_stale')
                if self.s.latched or self.sim!=0:
                    raise Stop('look_stale')
                with patch.object(motion,'yaw_path',lambda *_:u.copy()),patch.object(
                        motion,'envelope',lambda pkt:again if refined else chosen):
                    self.dispatch_from=reason
                    self.original_turn(a,float(u[-1,0]),packet)
                record['issued']=1
                self.note('reobserve','arrived',parent_node=record['node'],q=self.robot()[0])
                return
            raise failure
