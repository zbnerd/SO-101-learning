"""Remove only duplicated trailing commands. Keep the full live 15-frame HOME criterion."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import multiprocessing as mp
import platform
import numpy as np
import scipy
import torch

import phase109_focus as focus
from phase109_shell import ShortReturn, RoundEnvelope
from phase109_evidence import mounts, proof, read, save, table


class Settle(ShortReturn):
    def plan(self, seed, method):
        u, info = super().plan(seed, method)
        if u is None or info['method']!='direct':
            return u, info
        # trajectory adds 9 holds, and the stock HOME planner adds another 21.
        # Keep all moving frames and the final 21 holds. Still check the actual last 15.
        assert np.all(u[-31:]==u[-1])
        shortened = u[:-9].copy()
        assert np.array_equal(u,np.vstack([shortened,np.tile(shortened[-1],(9,1))]))
        reason, margin = self.check(shortened)
        info.update(full_frames=len(u), removed=0, recheck=reason,
                    moving_sha=sha256(u[:-30].tobytes()).hexdigest())
        if reason=='clear':
            info.update(seconds=len(shortened)/30, clearance_mm=margin*1000, removed=9)
            return shortened, info
        return u, info


class AuditEnvelope(RoundEnvelope):
    """Supplementary bounds, never an authorization. Use calibrated boxes on the empty rig."""
    audit = None

    def inspect(self, q):
        ans = super().inspect(q)
        if self.audit is None or not self.round_shell or ans[1]>=0:
            return ans
        # One feasible box point is an upper bound on the distance to the measured solid.
        # With strictly negative slack it proves that adding more normal directions cannot help.
        p = self.p
        x = self.centers[0].copy()
        x[2] = self.sizes[0,2]*1.5
        idx = np.flatnonzero(p.m.geom_type[self.robot]==int(p.mj.mjtGeom.mjGEOM_BOX))
        rot = p.d.geom_xmat[self.robot[idx]].reshape(-1,3,3)
        centers = ans[3][idx]
        local = np.einsum('ijk,ij->ik',rot,x-centers)
        sizes = self.bounds[idx,3:]
        point = centers + np.einsum('ijk,ik->ij',rot,np.clip(local,-sizes,sizes))
        xy = np.maximum(0,np.linalg.norm(point[:,:2]-x[:2],axis=1)-self.sizes[0,0])
        z = np.maximum(0,abs(point[:,2]-self.centers[0,2])-self.sizes[0,2])
        upper = np.hypot(xy,z)-self.pad_margin
        k = upper.argmin()
        if upper[k]*1000 < self.audit.get('upper_mm', np.inf):
            g = self.robot[idx[k]]
            self.audit.update(upper_mm=upper[k]*1000, link=p.m.body(p.m.geom_bodyid[g]).name,
                              geom=int(g), pan=q[0], witness_z=point[k,2])
        return ans

    def generate(self, method, seed, rise=0):
        self.audit = dict(kind='sweep',forecast=int(self.owner.forecast),
                          center_x=self.bin.center[0],center_y=self.bin.center[1],
                          pad_mm=self.pad_margin*1000,payload_mm=self.payload_margin*1000)
        try:
            info,u,points = super().generate(method,seed,rise)
            self.owner.audit.append(dict(self.audit,status=info['status'],planned=info['planned'],
                                    start_mm=info.get('start_mm'),lower_mm=info.get('clear_mm')))
            return info,u,points
        finally:
            self.audit = None


def worker(jobs):
    with patch.object(focus.experiment,'ShortReturn',Settle), \
         patch.object(focus.experiment,'RoundEnvelope',AuditEnvelope):
        return focus.worker(jobs)


if __name__=='__main__':
    torch.set_num_threads(1)
    pins, roots = mounts()
    proof(pins, roots['zo-proof'])
    refs = [r for r in read(roots['zo-proof']/'trials.csv') if r['track'] in pins['tracks']]
    items = {str(x['seed']):x for x in json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']}
    assert len(refs)==7
    jobs = [(items[r['seed']], 'both', r) for r in refs]
    save('setup.json', dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
          torch=str(torch.__version__), mujoco='3.3.7', hz=30, substeps=20, horizon=900, home='21_holds',
          source={f.name:focus.experiment.old.ledger.filehash(f) for f in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker, [jobs[i::3] for i in range(3)]), [])
    for key in records[0]:
        table(key+'.csv', [x for result in records for x in result[key]])
