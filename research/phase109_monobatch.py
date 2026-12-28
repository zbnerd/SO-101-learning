"""One immutable CPU run per batch, including controls that have no grasp authority."""
import json
from pathlib import Path

from phase109_mono import single,negative,cross
from phase109_floorbase import post,unique_split


def run():
    config = json.loads(Path('fixtures.json').read_bytes())
    tasks = config['tasks']
    checks = list(enumerate(config['controls']))
    worker = {'Mono':single,'Cross':cross.worker}[config['policy']]
    assert len(tasks) in (24,38)
    assert len(checks)==len({x['id'] for _,x in checks})
    unique_split([dict(x,placement=x['scene'],lineage=x['scene']) for x in tasks])
    post.torch.set_num_threads(1)
    pins,roots = post.mounts()
    post.proof(pins,roots['zo-proof'])
    mode = post.SPEC['paired'][0]
    jobs = [(item,None,mode) for item in tasks]
    digest = post.old.ledger.filehash
    post.save('setup.json',dict(python=post.platform.python_version(),numpy=post.np.__version__,
          scipy=post.scipy.__version__,torch=str(post.torch.__version__),mujoco='3.3.7',
          hz=30,substeps=20,horizon=900,protocol=digest(Path('posture.json')),
          fixtures=digest(Path('fixtures.json')),cases=[[j['seed'],m] for j,_,m in jobs],
          source={f.name:digest(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker,[jobs[i::3] for i in range(3)]),[])
        assert len(records)==len(jobs)
        for key in records[0]:
            post.table(key+'.csv',[x for result in records for x in result[key]])
        boundary = sum(pool.map(negative,[checks[i::3] for i in range(3)]),[])
        assert len(boundary)==3*len(checks)
        post.table('boundary.csv',boundary)


if __name__=='__main__':
    run()
