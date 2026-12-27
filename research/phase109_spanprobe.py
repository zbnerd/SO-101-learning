"""Paired timed observation with authentic LOOK dispatch and a hard stop before grasp planning."""
import json
from pathlib import Path
from time import perf_counter

from phase109_twinprobe import probe,post
from phase109_span import Guard,Span


def timed(args,item,arm,order):
    measure = {}
    class Policy(arm):
        def prepare(self):
            start = perf_counter()
            try:
                return super().prepare()
            finally:
                measure['prepare_ms'] = 1000*(perf_counter()-start)
                measure['packets'] = len(self.tape.packets)
                measure['detections'] = len(self.tape.detections)
                evidence = [x for x in self.audit if x['kind']=='diameter']
                assert len(evidence)<=1
                if evidence:
                    e, = evidence
                    assert e['phase']=='OBSERVE' and e['tick']==0
                    measure.update(diameter_mm=e['diameter_mm'],diameter_ms=e['wall_ms'],
                                   delta=e['status'],front_n=e['front_n'],top_n=e['top_n'])
    row = probe(args,item,Policy)
    row.update(controller=arm.__name__,order=order,**measure)
    return row


def job(cases):
    post.torch.set_num_threads(1)
    with post.old.rig() as args:
        assert args[0].mj.__version__=='3.3.7'
        return [timed(args,item,cls,j) for i,item in cases
                for j,cls in enumerate((Span,Guard) if i%2 else (Guard,Span))]


def run():
    post.torch.set_num_threads(1)
    pins,roots = post.mounts()
    post.proof(pins,roots['zo-proof'])
    cases = list(enumerate(json.loads(Path('fixtures.json').read_bytes())))
    assert cases and len({x['id'] for i,x in cases})==len(cases)
    assert not any(x['excluded'] for i,x in cases)
    digest = post.old.ledger.filehash
    post.save('setup.json',dict(fixtures=digest(Path('fixtures.json')),mujoco='3.3.7',
        python=post.platform.python_version(),numpy=post.np.__version__,torch=str(post.torch.__version__),
        source={f.name:digest(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        rows = sum(pool.map(job,[cases[i::3] for i in range(3)]),[])
    post.table('boundary.csv',rows)


if __name__=='__main__':
    run()
