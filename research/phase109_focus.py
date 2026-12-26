"""10.9 follow-up. Carry the measured rim through approach and the 9q fixed-camera crop."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import json
import multiprocessing as mp
import platform
import numpy as np
import scipy
import torch

import phase109_recovery as experiment
import phase09_place_scan as scan
import phase09_sight as view
from phase09_sight_motion import fb, arm
from phase109_evidence import mounts, proof, read, save, table
from phase109_shell import certified, projection, shape


def approach(b, p, s, u, objects, log):
    """9q refined_gate. Replace only the XY bin bound for registered, verified round bins."""
    mj, m, d, _, (qa, ua, lo, hi) = p.empty
    if not len(u) or not np.all((lo<=u)&(u<=hi)):
        return 'joint_limit'
    cube, = [x for x in objects if x.class_name=='block']
    dest, = [x for x in objects if x.class_name==b.name]
    if np.linalg.norm(dest.position[:2]-b.center)>.005:
        return 'inconsistent'
    fb.scenes.reset(mj,m,d,qa,ua,arm.h.sample(0,'empty'))
    va = m.jnt_dofadr[m.actuator_trnid[ua,0]]
    d.qpos[qa],d.qvel[va],d.ctrl[ua],d.qacc_warmstart[va] = s.q,s.velocity,s.ctrl,s.warm
    mj.mj_forward(m,d)
    ids = fb.old.robot_ids(m)
    boxes = m.geom_aabb[ids]
    radius, height = shape(b)
    radius += b.uncertainty+.004
    cube_radius = np.linalg.norm(cube.dimensions[:2])/2+.012
    log.update(checks=0, radius_mm=radius*1000, min_mm=None)
    center = np.r_[b.center,0.]
    def blocked():
        if d.ncon or d.warning.number.any():
            return True
        R = d.geom_xmat[ids].reshape(-1,3,3)
        c = d.geom_xpos[ids]+np.einsum('ijk,ik->ij',R,boxes[:,:3])
        e = np.einsum('ijk,ik->ij',abs(R),boxes[:,3:])
        if not np.isfinite(c).all() or not np.isfinite(e).all():
            return True
        lower = c[:,2]-e[:,2]
        near = (abs(c[:,:2]-cube.position[:2])<=e[:,:2]+cube_radius).all(1)
        if np.any(near & (lower<=cube.top[2]+.008)):
            return True
        ix = lower<=height+.008
        log['checks'] += 1
        if not np.any(ix):
            return False
        residual = projection(c[ix]-center, R[ix], boxes[ix,3:], radius).min()*1000
        log['min_mm'] = residual if log['min_mm'] is None else min(log['min_mm'],residual)
        return not residual>0

    if blocked():
        return 'initial_interference'
    for cmd in u:
        d.ctrl[ua] = cmd
        for _ in range(20):
            mj.mj_step(m,d)
            if blocked():
                return 'path'
    mj.mj_forward(m,d)
    return 'path' if blocked() else 'clear'


class Focus(experiment.Guided):
    def hooks(self, stack):
        super().hooks(stack)
        motion = experiment.fusion.motion
        old_gate, old_depths = motion.refined_gate, scan.depths

        def gate(b, p, s, u, objects):
            if not certified(b):
                return old_gate(b,p,s,u,objects)
            log = dict(kind='entry', frames=len(u))
            result = approach(b,p,s,u,objects,log)
            self.audit.append(dict(log, status=result))
            return result

        def depths(t,r,seed,index):
            pl = self.guard.instance
            if pl is None or not certified(pl.bin):
                return old_depths(t,r,seed,index)
            b = pl.bin
            centered = view.crop(t,r,seed,index,b.center)
            if index in (2,12):
                # Read-only pair at identical qpos, camera calibration, noise and time.
                before = t.d.qpos.copy()
                original = old_depths(t,r,seed,index)
                assert np.array_equal(before,t.d.qpos)
                for name,clouds in [('fixed',original),('centered',centered)]:
                    info, estimate = scan.measure(clouds,b)
                    self.audit.append(dict(kind=name,index=index,status='clear' if estimate else 'veto',
                        center_x=b.center[0],center_y=b.center[1],shift_mm=1000*np.linalg.norm(b.center-[.11,-.23]),
                        **info))
            return centered

        stack.enter_context(patch.object(motion, 'refined_gate', gate))
        stack.enter_context(patch.object(scan, 'depths', depths))


def worker(jobs):
    torch.set_num_threads(1)
    experiment.old.ledger.ROOT = Path('/kaggle/temp/focus109')
    records = []
    with experiment.old.rig() as args, patch.object(experiment,'Guided',Focus):
        assert args[0].mj.__version__=='3.3.7'
        for job in jobs:
            with patch.object(Focus,'audit',[],create=True):
                rec = experiment.run(args,*job)
                rec['sensing'] = [dict(original=job[2]['track'], **x) for x in Focus.audit]
                records.append(rec)
                print('checks',job[2]['track'], Focus.audit[:1], Focus.audit[-2:],flush=True)
    return records


if __name__=='__main__':
    torch.set_num_threads(1)
    pins, roots = mounts()
    proof(pins, roots['zo-proof'])
    refs = [r for r in read(roots['zo-proof']/'trials.csv') if r['track'] in pins['tracks']]
    items = {str(x['seed']):x for x in json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']}
    assert len(refs)==7
    jobs = [(items[r['seed']], 'both', r) for r in refs]
    save('setup.json', dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
          torch=str(torch.__version__), mujoco='3.3.7', hz=30, substeps=20, horizon=900,
          source={f.name:experiment.old.ledger.filehash(f) for f in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker, [jobs[i::3] for i in range(3)]), [])
    for key in records[0]:
        table(key+'.csv', [x for result in records for x in result[key]])
