"""Post-hoc channels only. No decisions are made inside the observer."""
import numpy as np
from phase09_place_task import Tape,h
from phase09_lift_audit import angle


class Trace(Tape):
    def __init__(self,t):
        super().__init__(t)
        self.samples=[]
        self.cube=t.m.geom("block_shape").id
        self.body=[g for g,b in enumerate(t.m.geom_bodyid)
                   if t.m.body(b).name in ("gripper","moving_jaw_so101_v1")
                   and g not in t.pads and (t.m.geom_contype[g] or t.m.geom_conaffinity[g])]
        self.pairs=[]
        self.small=np.full(3,np.inf)
        self.peak=np.zeros(2)
        self.start=None
        self.prev=None
        self.begin=0

    def mj_step(self,m,d):
        t=self.t
        active=d is t.d and self.stage=="withdraw"
        if active:
            q=d.qpos[t.qa].copy()
            ctrl=d.ctrl[t.ua].copy()
        super().mj_step(m,d)
        if not active:
            return
        # Position data and solver contacts correspond to the pre-integration instant.
        obj=d.body("block")
        tcp=t.tcp()
        centres=d.geom_xpos[t.pads]
        rot=d.geom_xmat[t.pads].reshape(2,3,3)
        half=m.geom_size[t.pads]
        if self.start is None:
            self.start=(tcp,centres,rot,obj.xpos.copy(),obj.xmat.copy())
            self.begin=self.steps
        k=self.steps-self.begin
        force=np.zeros(2)
        w=np.zeros(6)
        for i,pair in enumerate(d.contact.geom):
            for side,g in enumerate(t.pads):
                if g in pair:
                    self.api.mj_contactForce(m,d,i,w)
                    force[side]+=max(0,w[0])
        gap=[self.api.mj_geomDistance(m,d,g,self.cube,.20,None) for g in t.pads+self.body]
        distances=np.array([*gap[:2],min(gap[2:],default=.20)])*1000
        # Express pad poses in cube coordinates to vectorise the independent SAT audit.
        Q=obj.xmat.reshape(3,3)
        self.pairs.append(((centres-obj.xpos)@Q,Q.T@rot))
        self.small=np.minimum(self.small,distances)
        self.peak=np.maximum(self.peak,force)
        if k%20 and max(force)<.15:
            return
        tcp0,pos0,r0,x0,o0=self.start
        # Distinguish translation from orientation and aperture using the pad corners.
        corners=np.array(np.meshgrid(*[[-1,1]]*3)).reshape(3,-1).T
        axis=(pos0[1]-pos0[0])/np.linalg.norm(pos0[1]-pos0[0])
        def edge(pos,R):
            return np.max((pos[0]+(corners*half[0])@R[0].T)@axis)
        advance=(edge(centres,rot)-edge(pos0,r0))*1000
        move=(tcp-tcp0)@axis*1000
        row=dict(step=k,second=k*m.opt.timestep,pitch=np.pi/2-q[1:4].sum(),jaw=q[5],
                 gap_mm=h.gap_distance(m,d,t.pads)*1000,left=force[0],right=force[1],
                 dl=distances[0],dr=distances[1],db=distances[2],advance=advance,
                 translation=move,residual=advance-move,opening_change=(q[5]-self.samples[0]["jaw"] if k else 0),
                 rotation=angle(obj.xmat,o0),shift=1000*np.linalg.norm(obj.xpos-x0))
        for label,values in (("tcp",tcp),("left",centres[0]),("right",centres[1]),
                             ("cube",obj.xpos),("q",q),("u",ctrl),("quat",d.body("gripper").xquat),
                             ("cq",obj.xquat)):
            row.update({label+str(i):v for i,v in enumerate(values)})
        self.samples.append(row)

    def totals(self):
        if not self.samples:
            return {}
        from phase09_withdraw_sweep import sat
        v,R=map(np.asarray,zip(*self.pairs))
        m=self.t.m
        signed=np.stack([sat(v[:,i],R[:,i],m.geom_size[g],np.zeros(3),np.eye(3),
                            m.geom_size[self.cube]) for i,g in enumerate(self.t.pads)])*1000
        for sample in self.samples:
            sample["sat_l"],sample["sat_r"]=signed[:,sample["step"]]
        return dict(min_left=signed[0].min(),min_right=signed[1].min(),min_body_raw=self.small[2],
                    raw_left=self.small[0],raw_right=self.small[1],
                    left_peak=self.peak[0],right_peak=self.peak[1],
                    end_pitch=self.samples[-1]["pitch"],end_time=self.samples[-1]["second"],
                    pad_half_mm="/".join(map(str,(1000*self.t.m.geom_size[self.t.pads]).ravel())))
