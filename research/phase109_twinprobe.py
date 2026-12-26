"""Ambiguous two-block task. Only supervised LOOK is possible, never planning a grasp."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from phase109_glimpsefix import Reviewed,post,cam,Audit,Stop
from phase109_twinguard import Shield,Guard


def probe(args,item,agent):
    t = args[0]
    s = item['seed']
    scene = post.old.layout(item)
    t.configure(s,False)
    second = [item['x'],item['y']]
    t.place([*scene.props(cam.scene.prop),cam.scene.prop('second_block',second,0)])
    ledger = post.old.ledger
    with TemporaryDirectory() as tmp, patch.object(ledger,'ROOT',Path(tmp)), ExitStack() as st:
        db = ledger.episode('twinprobe',s,item['scene'],'diagnostic','ambiguity')
        Shield.residual = None
        a = agent(*args,s)
        a.configure('C')
        a.preview_only = False
        a.audit = []
        a.mode = post.SPEC['paired'][0]
        a.tape = ledger.Capture(t,a,db)
        a.tape.audit = Audit(t,scene.shape)
        st.enter_context(a.tape.observe())
        st.enter_context(patch.object(t,'mj',a.tape))
        a.hooks(st)
        authorize,go = a.authorize,a.go

        def observation_only(*args,**kwargs):
            assert a.c.state=='LOOK'
            return authorize(*args,**kwargs)

        def before_grasp(state):
            if state=='PLAN_GRASP':
                raise Stop('planning_boundary')
            return go(state)

        st.enter_context(patch.object(a,'authorize',observation_only))
        st.enter_context(patch.object(a,'go',before_grasp))
        try:
            a.prepare()
            raise AssertionError('unbounded trial')
        except Stop as e:
            reason = str(e)
        assert a.tape.steps==a.s.count and set(a.tape.states)<={'LOOK'}
        assert all(x[1]=='LOOK' for x in a.tape.segments)
        assert not any(e['state'] in ('PLAN_GRASP','PLAN_APPROACH','APPROACH') for e in a.events)
        assert not a.s.latched and reason!='look_contact'
        # Scoring only, after termination. Include a false authorization of either
        # block, even if the nearest one is the original cube.
        anchor = a.c.observation.get('anchor')
        result = dict(id=item['id'],seed=s,controller=agent.__name__,reason=reason,
            state=a.c.state,plan=int(reason=='planning_boundary'),steps=a.tape.steps,
            selected=int(any(e['state']=='ESTIMATE_POSE' for e in a.events)),
            look=sum(x.get('arrived',0) for x in a.looks),latched=a.s.latched,
            reviewed=sum(x['kind']=='review' for x in a.audit),
            extent_mm=None if Shield.residual is None else Shield.residual*1000)
        singleton = [x for x in a.audit if x['kind']=='singleton']
        if singleton:
            evidence, = singleton
            result.update({k:evidence[k] for k in ('front_mm','top_mm','shift','wall_ms')})
        if anchor is not None:
            xy = anchor.item.position[:2]
            result.update(block_mm=1000*np.linalg.norm(xy-scene.cube[:2]),
                          second_mm=1000*np.linalg.norm(xy-second),cx=xy[0],cy=xy[1])
        if a.tape.steps:
            result.update(min_mm=min(x['min_mm'] for x in a.looks if x.get('arrived')))
        return result


def job(cases):
    post.torch.set_num_threads(1)
    with post.old.rig() as args:
        assert args[0].mj.__version__=='3.3.7'
        return [probe(args,item,cls) for item in cases for cls in (Reviewed,Shield,Guard)]


if __name__=='__main__':
    post.torch.set_num_threads(1)
    pins,roots = post.mounts()
    post.proof(pins,roots['zo-proof'])
    cases = json.loads(Path('fixtures.json').read_bytes())
    assert len(cases)==len({i['id'] for i in cases})==154 and not any(i['excluded'] for i in cases)
    digest = post.old.ledger.filehash
    post.save('setup.json',dict(fixtures=digest(Path('fixtures.json')),mujoco='3.3.7',
        python=post.platform.python_version(),numpy=post.np.__version__,torch=str(post.torch.__version__),
        source={f.name:digest(f) for f in Path.cwd().glob('phase*.py')}))
    with post.mp.get_context('spawn').Pool(3) as pool:
        rows = sum(pool.map(job,[cases[i::3] for i in range(3)]),[])
    post.table('boundary.csv',rows)
