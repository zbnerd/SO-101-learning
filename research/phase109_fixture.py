"""New registered pick station only. Not a replacement for the 9n/10.8 perception stack."""
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import numpy as np
from phase109_collect import ROOT, init, local_rig
from phase09_fsm_task import Task, Stop, fb, arm, bins, cam
from phase09_compare import Audit,ScoredStream

PICK=np.array([.177,.15])

def parts(seed,shape):
    rng=np.random.default_rng(seed)
    return [cam.scene.prop('block',PICK+rng.uniform(-.0002,.0002,2),0),
            cam.scene.prop(shape,np.array([.112,-.229])+rng.uniform(-.002,.002,2),1)]

class Station(Task):
    """Fixed nominal socket, hidden sub-mm perturbation. All motions go through Stream."""
    def prepare(self):
        t=self.t
        self.tape.audit=Audit(t,self.rec['shape'])
        self.go('OBSERVE')
        packet,(b,status)=bins.observe(t,self.r,self.seed,0)
        if b is None or status!='clear':
            raise Stop('bin_'+status)
        self.first=b
        self.observed(bin=b)
        self.go('SELECT_TARGET')
        self.c.target='registered_socket'
        self.c.destination='rim'
        self.go('ESTIMATE_POSE')
        self.observed(socket=PICK)
        self.go('PLAN_GRASP')
        self.goal=arm.Target(PICK.copy(),0.,.028,.028)
        c=SimpleNamespace(pre=np.r_[PICK,.079],yaw=0.)
        if not cam.geo.solve_pose(self.p,c):
            raise Stop('pre_ik')
        self.go('PLAN_APPROACH')
        s=fb.Robot.read(t)
        u=s.ctrl+arm.ramp(65)[:,None]*(c.q-s.ctrl)
        u=np.vstack([u,np.tile(c.q,(18,1))])
        if (arm.rates(s.ctrl,u)>arm.MAX_RATE).any():
            raise Stop('pre_rate')
        items=[SimpleNamespace(position=np.r_[xy,z/2],top=np.r_[xy,z],dimensions=np.r_[size,z])
               for xy,z,size in [(PICK,.028,[.029,.029]),(b.center,b.height,b.outer)]]
        why=fb.safe(self.p,s,u,items)
        if why!='clear': raise Stop('pre_'+why)
        self.go("APPROACH")
        self.authorize(u,False)
        for cmd in u:
            why=cam.advance(t,cmd)
            if why!='ok': raise Stop(why)
        if np.linalg.norm(t.tcp()-c.pre)>.005 or max(abs(t.d.qvel[t.va]))>.02:
            raise Stop('approach')
        return len(u)

    def adaptive(self,pre,log):
        rec,goal=self.rec,self.goal
        rec.update(pre_frames=pre,down=0,width_mm=goal.width*1000,x_est=goal.xy[0],y_est=goal.xy[1],axis_est=goal.yaw)
        for stage,z,n in (('approach',.068,32),('lower',.018,40),('close',.018,0)):
            if stage=='lower':
                self.go('REOBSERVE')
                # A fresh calibrated depth check at the registered fixture.
                from phase09_sight import shift
                with shift(self.t,-.17):
                    pkt,_=bins.observe(self.t,self.r,self.seed,pre+len(log))
                xyz,_,mask=bins.cloud(pkt)
                near=xyz[mask & (np.linalg.norm(xyz[:,:,:2]-PICK,axis=2)<.019)]
                surface=near[(near[:,2]>.025)&(near[:,2]<.031)]
                if len(surface)<12 or np.linalg.norm(surface[:,:2].mean(0)-PICK)>.005:
                    raise Stop('socket_unconfirmed')
                self.go('DESCEND')
            if stage=='close': self.go('GRASP')
            self.observed(goal=goal,encoder=self.robot()[0])
            why=self.grasp_segment(stage,goal,z,n,log)
            if why!='ok': raise Stop(stage+'_'+why)
            if stage=='lower': rec['down']=1
        return 'finished'

def prefix(args,seed):
    t=args[0]
    t.configure(seed,False)
    t.place(parts(seed,'round_bin'))
    a=Station(*args,seed)
    a.tape=ScoredStream(t,a)
    with patch.object(t,'mj',a.tape):
        pre=a.prepare()
        result=a.grasp(pre)
        a.tape.prefix(a.rec)
    print('prefix',a.sim,t.tcp(),a.rec['qualified'],a.rec['hold'],flush=True)
    return a,result

if __name__=='__main__':
    z,_,_=init(Path.cwd()/'results/local/fixture109',ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        a,res=prefix(args,5910000)
        from phase09_place import transfer_plan
        pl,u,why=transfer_plan(a.t,a.p,res,a.seed,'B',a.rec)
        print(why,a.rec,flush=True)
