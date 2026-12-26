"""Run all predeclared uncertain branches with the native 14 mm reader, plus no-motion controls."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phase109_glimpsereview import Reviewed, Glimpse, first, cam, Stop, worker
from phase09_expert import unique_split
from phase09_gates_shadow import make_scene
from phase09_compare import Audit

post = first.post


def boundary(args,item,case,agent):
    t = args[0]
    s = item['seed']
    scene = post.old.layout(item)
    if case=='absent':
        t.configure(s,False)
        t.place(scene.props(cam.scene.prop)[1:])
    else:
        make_scene(t,scene,s,case)
    ledger = post.old.ledger
    with TemporaryDirectory() as tmp, patch.object(ledger,'ROOT',Path(tmp)), ExitStack() as st:
        db = ledger.episode('glimpsecheck',s,item['scene'],'diagnostic','observe')
        a = agent(*args,s)
        a.configure('C')
        a.preview_only = False
        a.audit = []
        a.mode = post.SPEC['paired'][0]
        a.tape = ledger.Capture(t,a,db)
        a.tape.audit = Audit(t,scene.shape)
        st.enter_context(a.tape.observe())
        a.hooks(st)
        st.enter_context(patch.object(a,'authorize',side_effect=Stop('dispatch_boundary')))
        st.enter_context(patch.object(a,'rank',side_effect=Stop('planning_boundary')))
        try:
            a.prepare()
            raise AssertionError('unbounded trial')
        except Stop as e:
            reason = str(e)
        assert not a.tape.steps and t.d.time==0.
        return dict(seed=s,case=case,controller=agent.__name__,state=a.c.state,reason=reason,
                    request=int(any(x['kind']=='glimpse_turn' for x in a.audit)),
                    native=sum(x['kind']=='native_review' for x in a.audit),
                    target=int(any(x['state']=='ESTIMATE_POSE' for x in a.events)),steps=0)


def main():
    data = json.loads(Path('fixtures.json').read_bytes())
    items = data['uncertain']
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
    with post.old.rig() as args:
        rows = [boundary(args,item,case,Reviewed) for item in data['controls']
                for case in ('absent','multiple','unknown','obstacle','occupied')]
        rows.extend(boundary(args,item,'present',agent) for item in items for agent in (Glimpse,Reviewed))
    post.table('boundary.csv',rows)


if __name__=='__main__':
    main()
