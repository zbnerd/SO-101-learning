"""Additional control only. Compare identical two-cube fixtures under physical camera occlusion."""
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from phase109_span import Early,Span,Guard,Stop,certified
from phase109_spanprobe import timed,post
from phase109_spanscreen import screen
from phase109_spanrays import blocked_pixels


class Reference(Early):
    def sense(self,t,r,s,frame):
        answer = super().sense(t,r,s,frame)
        packet,(b,status) = answer
        if (self.c.state=='OBSERVE' and not self.tape.steps and not self.sim and not self.s.latched
                and status=='clear' and b is not None and certified(b)):
            tic = perf_counter()
            try:
                pixels = blocked_pixels(packet)
            except ValueError as exc:
                raise Stop('invalid_front') from exc
            self.record('front_reference',pixels=pixels,wall_ms=1000*(perf_counter()-tic))
            if pixels:
                raise Stop('front_obstruction')
        return answer


class Protected(Span,Reference):
    """After the 48 mm check, before the original target checks."""


def job(cases):
    post.torch.set_num_threads(1)
    rows = []
    with post.old.rig() as args:
        assert args[0].mj.__version__=='3.3.7'
        for i,item in cases:
            policies = [Guard,Span,Protected]
            with screen(args[0],item['width'],item['background']=='fixed'):
                for j in range(3):
                    arm = policies[(i+j)%3]
                    measurements = {}
                    original = arm.record

                    def capture(self,kind,**values):
                        if kind=='front_reference':
                            measurements.update(ref_pixels=values['pixels'],ref_ms=values['wall_ms'])
                        return original(self,kind,**values)

                    with patch.object(arm,'record',capture):
                        result = timed(args,item,arm,j)
                    rows.append(dict(result,**measurements))
    return rows


if __name__=='__main__':
    post.torch.set_num_threads(1)
    pins,roots = post.mounts()
    post.proof(pins,roots['zo-proof'])
    items = list(enumerate(json.loads(Path('fixtures.json').read_bytes())))
    assert len(items)==len({x['id'] for _,x in items})==60
    digest = post.old.ledger.filehash
    post.save('setup.json',dict(fixtures=digest(Path('fixtures.json')),mujoco='3.3.7',
        python=post.platform.python_version(),numpy=post.np.__version__,torch=str(post.torch.__version__),
        source={f.name:digest(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        result = sum(pool.map(job,[items[i::3] for i in range(3)]),[])
    post.table('boundary.csv',result)
