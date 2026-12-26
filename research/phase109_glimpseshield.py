"""Independent pre-dispatch experiment only. The hook may veto an already-ready HOME target."""
import json
from pathlib import Path

from phase109_glimpsefix import Reviewed,post,boundary,Stop
from phase109_roinew import Region
from phase109_glimpsefront import outside,extent


class Shield(Reviewed):
    residual = None

    def sense(self,t,r,s,frame):
        packet,(b,status) = answer = super().sense(t,r,s,frame)
        if (self.c.state!='OBSERVE' or self.tape.steps or self.sim or
                self.first_result is None or self.first_result[0] is None or
                b is None or status!='clear' or self.reference is not None):
            return answer
        xy = self.first_result[0].item.position[:2]
        try:
            pts = outside(packet,b.center)
        except ValueError as e:
            raise Stop('invalid_depth') from e
        Shield.residual = max(extent(p,xy) for p in pts)
        if Shield.residual>.024:
            raise Stop('unexplained_foreground')
        return answer


def job(tasks):
    post.torch.set_num_threads(1)
    results = []
    with post.old.rig() as args:
        for item,case in tasks:
            for controller in ((Reviewed,Shield) if case=='present' else (Region,Shield)):
                Shield.residual = None
                row = boundary(args,item,case,controller)
                row['extent_mm'] = 1000*Shield.residual if Shield.residual is not None else None
                results.append(row)
    return results


if __name__=='__main__':
    post.torch.set_num_threads(1)
    data = json.loads(Path('fixtures.json').read_bytes())
    pins,roots = post.mounts()
    post.proof(pins,roots['zo-proof'])
    cases = [(i,c) for i in data['controls'] for c in ('absent','multiple','unknown','obstacle','occupied')]
    cases.extend((i,'present') for i in data['positive'])
    assert len(cases)==86
    digest = post.old.ledger.filehash
    post.save('setup.json',dict(fixtures=digest(Path('fixtures.json')),mujoco='3.3.7',
        python=post.platform.python_version(),numpy=post.np.__version__,torch=str(post.torch.__version__),
        source={f.name:digest(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        rows = sum(pool.map(job,[cases[i::3] for i in range(3)]),[])
    post.table('boundary.csv',rows)
