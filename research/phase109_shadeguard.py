"""Pre-dispatch checks with the original classifier. Stop before planning a grasp."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import numpy as np
from phase109_gaprun import post,allowance
from phase109_shade import Shade,Stop,cam
from phase09_gates_shadow import make_scene
from phase09_compare import Audit


def sample(args,item,case):
    t=args[0]
    seed=item['seed']
    scene=post.old.layout(item)
    if case=='absent':
        t.configure(seed,False)
        t.place(scene.props(cam.scene.prop)[1:])
    else:
        make_scene(t,scene,seed,case)
    ledger=post.old.ledger
    with TemporaryDirectory() as tmp,patch.object(ledger,'ROOT',Path(tmp)),ExitStack() as stack:
        db=ledger.episode('shadecheck',seed,item['scene'],'diagnostic','observe')
        a=Shade(*args,seed)
        a.configure('C')
        a.preview_only=False
        a.audit=[]
        a.mode=post.SPEC['paired'][0]
        a.tape=ledger.Capture(t,a,db)
        a.tape.audit=Audit(t,scene.shape)
        stack.enter_context(a.tape.observe())
        stack.enter_context(patch.object(t,'mj',a.tape))
        a.hooks(stack)
        authorize,go=a.authorize,a.go
        def before_grasp(state):
            if state=='PLAN_GRASP':
                raise Stop('boundary')
            return go(state)
        def authorize_look(*args,**kwargs):
            if case!='present':
                raise Stop('negative_boundary')
            assert a.c.state=='LOOK'
            return authorize(*args,**kwargs)
        stack.enter_context(patch.object(a,'authorize',authorize_look))
        stack.enter_context(patch.object(a,'go',before_grasp))
        try:
            a.prepare()
            raise AssertionError('should have stopped at observation boundary')
        except Stop as exc:
            reason=str(exc)
        assert a.tape.steps==a.s.count and set(a.tape.states)<={'LOOK'}
        assert case=='present' or not a.tape.steps
        anchor=a.c.observation.get('anchor')
        err='' if anchor is None else 1000*np.linalg.norm(anchor.item.position[:2]-scene.cube[:2])
        result=dict(seed=seed,case=case,stop=reason,steps=a.tape.steps,plan=int(reason=='boundary'),
                    err_mm=err,attempted=int(a.attempted),latched=a.s.latched,
                    confirm=sum(r['kind']=='shade_confirm' for r in a.audit))
        return result,[dict(seed=seed,case=case,**e) for e in a.audit if e['kind'].startswith('shade')]


def check(jobs):
    with post.old.rig() as args,allowance(3):
        return [sample(args,*j) for j in jobs]


def run():
    post.torch.set_num_threads(1)
    post.mounts()
    tasks=json.loads(Path('fixtures.json').read_bytes())['items']
    jobs=[(x,'present') for x in tasks]
    jobs.extend((x,case) for x in tasks[::4] for case in ('absent','multiple','unknown','obstacle','occupied'))
    with post.mp.get_context('spawn').Pool(3) as pool:
        rows=sum(pool.map(check,[jobs[i::3] for i in range(3)]),[])
    post.table('boundary.csv',[x for x,_ in rows])
    post.table('calls.csv',[v for _,calls in rows for v in calls])


if __name__=='__main__':
    run()
