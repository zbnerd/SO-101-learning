"""Private CPU. Paired 7+12 rollouts and a two-scene factorial with the original supervisor."""
from pathlib import Path
from unittest.mock import patch
import json
import multiprocessing as mp
import platform
import numpy as np
import scipy
import torch

from phase09_compare import stamp
from phase09_gates_chain import arm, cam
from phase109_focus import Focus, experiment
from phase109_settle import AuditEnvelope, Settle
from phase109_evidence import OUT, mounts, proof, read, save, table

old = experiment.old
SPEC = json.loads(Path('posture.json').read_bytes())


def reverse(p, c, solve, log):
    """Same prepoint, reverse the signed pad vector. Reject an unreachable wrist branch."""
    if not solve(p,c):
        log.update(status='stock_ik')
        return False
    geo = cam.geo
    stock = c.q.copy()
    c.q = None
    angle = geo.pad_pose(p.d,p.pads)[1]
    yaw = angle+np.pi
    log.update(stock_yaw=angle,stock_roll=stock[4],status='reverse_ik')

    def residual(x):
        p.d.qpos[p.qa] = np.r_[x,stock[5]]
        p.mj.mj_forward(p.m,p.d)
        tcp,a = geo.pad_pose(p.d,p.pads)
        return np.r_[tcp-c.pre,.1*(sum(x[1:4])-np.pi/2+.16),.07*geo.wrap(a-yaw,2*np.pi)]

    low,high = p.lo[:5]+.001,p.hi[:5]-.001
    x = stock[:5].copy()
    x[4] -= np.copysign(np.pi,x[4])
    sol = geo.least_squares(residual,np.clip(x,low,high),bounds=(low,high),max_nfev=28,gtol=1e-9)
    e = residual(sol.x)
    a = geo.pad_pose(p.d,p.pads)[1]
    if (np.linalg.norm(e[:3])>=.0005 or max(abs(e[3:]))>=.0005 or
            abs(.07*geo.wrap(a-c.yaw))>=.0005):
        return False
    c.q = np.r_[sol.x,stock[5]]
    c.approach = -p.d.body('gripper').xmat.reshape(3,3)[:,2].copy()
    log.update(status='solved',reverse_yaw=a,reverse_roll=c.q[4])
    return True


class Posture(Focus):
    mode = None
    audit = None

    def hooks(self,stack):
        super().hooks(stack)
        axis,jaw,_ = self.mode.split('-')
        propose,solve = cam.geo.proposals,cam.geo.solve_pose

        def subset(obs):
            choices = propose(obs)
            keep = []
            for c in choices:
                a = 'x' if abs(np.cos(c.yaw))>=abs(np.sin(c.yaw)) else 'y'
                use = axis in ('all',a)
                self.audit.append(dict(kind='proposal',axis=a,yaw=c.yaw,eligible=int(use),status=c.reason))
                if use:
                    keep.append(c)
            return keep

        def flip(p,c):
            info = dict(kind='wrist',yaw=c.yaw)
            self.audit.append(info)
            return reverse(p,c,solve,info)

        stack.enter_context(patch.object(cam.geo,'proposals',subset))
        if jaw=='reverse':
            stack.enter_context(patch.object(cam.geo,'solve_pose',flip))

    def rank(self,*args):
        start = len(self.choices)
        result = super().rank(*args)
        for i,c in enumerate(self.choices[start:],start):
            self.audit.append(dict(kind='choice',choice=i,yaw=c['yaw'],pad_yaw=c.get('axis'),
                                   roll=c.get('roll'),selected=c['selected'],status=c['reason']))
        return result


class Transport(AuditEnvelope):
    def waypoints(self,method,rise,seed):
        profile = SPEC['profiles'][self.owner.mode.split('-')[-1]]
        if profile is None or method!='B':
            path,why,z = super().waypoints(method,rise,seed)
        else:
            extra,tilt = profile
            ceiling = max([self.bin.height]+[h for _,_,h in self.obstacles if h<=.079])
            z = max(self.tcp[2],ceiling+self.below+.014)+.001*extra
            s = self.state.q
            path,why = [],'raised'
            for name,xy in [('via',self.tcp[:2]),('goal',self.goal_xy)]:
                for init in (s,(self.p.lo+self.p.hi)*.5,s*[0,1,1,1,-1,1]):
                    q = arm.solve(self.p,init,np.r_[xy,z],self.yaw,s[5],tilt)
                    if q is not None:
                        break
                if q is None:
                    path,why = None,name+'_ik'
                    break
                path.append(q)
        if self.audit is not None:
            self.audit.update(method=method,round_shell=int(self.round_shell),pan_start=self.state.q[0],
                              pad_yaw=self.yaw,height_mm=z*1000,radius_mm=self.sizes[0,0]*1000,
                              shell_height_mm=self.sizes[0,2]*2000)
            if path:
                self.audit.update(pan_goal=path[-1][0],pitch=np.pi/2-sum(path[-1][1:4]))
        return path,why,z


def worker(jobs):
    torch.set_num_threads(1)
    records = []
    with old.rig() as args, patch.object(experiment,'Guided',Posture), \
         patch.object(experiment,'ShortReturn',Settle), patch.object(experiment,'RoundEnvelope',Transport):
        t = args[0]
        assert t.mj.__version__=='3.3.7'
        for item,reference,mode in jobs:
            if reference is None:
                # Fixture-only check. measure() independently configures and places the same scene.
                scene = old.layout(item)
                t.configure(item['seed'],False)
                t.place(scene.props(cam.scene.prop))
                reference = dict(track=f"{item['group']}_{item['seed']}_pilot",
                                 scene=item['scene'],initial=stamp(t,scene.shape))
            (OUT/mode).mkdir(exist_ok=True)
            with patch.object(Posture,'mode',mode), patch.object(Posture,'audit',[]), \
                 patch.object(old.ledger,'ROOT',Path('/kaggle/temp/post109')/mode), \
                 patch.object(experiment,'OUT',OUT/mode), patch.object(old.h,'OUT',OUT/mode):
                rec = experiment.run(args,item,'both',reference)
                rec['sensing'] = [dict(original=reference['track'],**x) for x in Posture.audit]
            receipt = rec['receipts'][0]
            receipt['path'] = mode+'/'+receipt['path']
            for rows in rec.values():
                for row in rows:
                    row.update(mode=mode)
            records.append(rec)
            print('POST',mode,reference['track'],rec['trials'][0]['stop'],flush=True)
    return records


def main(index=None):
    torch.set_num_threads(1)
    pins,roots = mounts()
    proof(pins,roots['zo-proof'])
    refs = [r for r in read(roots['zo-proof']/'trials.csv') if r['track'] in pins['tracks']]
    items = {str(x['seed']):x for x in json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']}
    assert len(refs)==7
    if index is None:
        jobs = [(items[r['seed']],r,m) for m in SPEC['factorial'] if m not in SPEC['paired']
                for r in refs if int(r['seed']) in SPEC['blocked']]
        assert len(jobs)==20
    else:
        mode = SPEC['paired'][index]
        jobs = [(items[r['seed']],r,mode) for r in refs]+[(i,None,mode) for i in SPEC['pilot']]
        assert len(jobs)==19
    save('setup.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
         torch=str(torch.__version__),mujoco='3.3.7',hz=30,substeps=20,horizon=900,
         protocol=old.ledger.filehash(Path('posture.json')),cases=[[j['seed'],m] for j,_,m in jobs],
         source={f.name:old.ledger.filehash(f) for f in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
    assert len(records)==len(jobs)
    for key in records[0]:
        table(key+'.csv',[x for result in records for x in result[key]])


if __name__=='__main__':
    main()
