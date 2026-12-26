"""Re-run the frozen two-view policy on frozen, never-before-run diagnostic scenes."""
import json
from pathlib import Path
from phase109_viewpair import first, worker
from phase09_expert import unique_split

post = first.post


def fresh(worker):
    registry = json.loads(Path('fixtures.json').read_bytes())
    items = registry['random']+registry['positive']
    assert len(items)==24
    unique_split([dict(x,id=str(x['seed']),placement=x['scene'],lineage=x['scene']) for x in items])
    post.torch.set_num_threads(1)
    pins,roots = post.mounts()
    post.proof(pins,roots['zo-proof'])
    mode = post.SPEC['paired'][0]
    jobs = [(item,None,mode) for item in items]
    filehash = post.old.ledger.filehash
    post.save('setup.json',dict(python=post.platform.python_version(),numpy=post.np.__version__,
          scipy=post.scipy.__version__,torch=str(post.torch.__version__),mujoco='3.3.7',
          hz=30,substeps=20,horizon=900,protocol=filehash(Path('posture.json')),
          fixtures=filehash(Path('fixtures.json')),cases=[[j['seed'],m] for j,_,m in jobs],
          source={f.name:filehash(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
    assert len(records)==len(jobs)
    for key in records[0]:
        post.table(key+'.csv',[x for result in records for x in result[key]])


if __name__=='__main__':
    fresh(worker)
