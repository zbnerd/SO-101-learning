"""Identical paired execution and scoring for the frozen 122 mm baseline and view candidates."""
from pathlib import Path
import json
from phase109_gaprun import post
from phase109_sim import worker as baseline


def run(worker=baseline):
    post.torch.set_num_threads(1)
    cfg=json.loads(Path('fixtures.json').read_bytes())
    items=cfg['items']
    assert len(items)==len({x['seed'] for x in items})==len({x['scene'] for x in items})
    assert all(x['group']=='both' and x['split']=='diagnostic' and not x['seed']%2 for x in items)
    mode=post.SPEC['paired'][0]
    jobs=[(x,dict(track=f"both_{x['seed']}_pilot",scene=x['scene'],initial=x['initial']),mode) for x in items]
    post.mounts()
    h=post.old.ledger.filehash
    post.save('setup.json',dict(job=cfg['job'],fixtures=h(Path('fixtures.json')),nominal_mm=122,
        python=post.platform.python_version(),torch=str(post.torch.__version__),
        numpy=post.np.__version__,scipy=post.scipy.__version__,mujoco='3.3.7',hz=30,substeps=20,deadline=30,
        source={f.name:h(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        rows=sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
    for name in rows[0]:
        post.table(name+'.csv',[v for row in rows for v in row[name]])


if __name__=='__main__':
    run()
