"""Observe only. Stop at the planning boundary for either of the two indistinguishable blocks."""
import json
from pathlib import Path
from unittest.mock import patch

from phase109_cross import Cross,Span,Lock,screen
from phase109_spanprobe import timed,post


def job(cases):
    post.torch.set_num_threads(1)
    rows = []
    with post.old.rig() as args:
        assert args[0].mj.__version__=='3.3.7'
        for i,item in cases:
            policies = [Span,Lock,Cross]
            with screen(args[0],item['width'],item['background']=='fixed'):
                for j in range(len(policies)):
                    policy = policies[(i+j)%len(policies)]
                    info = {}
                    original = policy.record

                    def collect(self,kind,**values):
                        if kind=='cross':
                            assert not info
                            info.update({'cross_'+k:v for k,v in values.items()})
                        return original(self,kind,**values)

                    with patch.object(policy,'record',collect):
                        result = timed(args,item,policy,j)
                    rows.append(dict(result,**info))
    return rows


def run():
    post.torch.set_num_threads(1)
    pins,roots = post.mounts()
    post.proof(pins,roots['zo-proof'])
    items = list(enumerate(json.loads(Path('fixtures.json').read_bytes())))
    assert len(items)==len({x['id'] for _,x in items}) and not any(x['excluded'] for _,x in items)
    digest = post.old.ledger.filehash
    post.save('setup.json',dict(fixtures=digest(Path('fixtures.json')),mujoco='3.3.7',
        python=post.platform.python_version(),numpy=post.np.__version__,torch=str(post.torch.__version__),
        source={f.name:digest(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        result = sum(pool.map(job,[items[i::3] for i in range(3)]),[])
    post.table('boundary.csv',result)


if __name__=='__main__':
    run()
