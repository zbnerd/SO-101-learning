"""Local deterministic collection. A primary outcome and a counterfactual when available."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import argparse, json, multiprocessing as mp
import numpy as np
from phase110_layouts import ROOT, OUT as PREVIOUS, MODELS, open_rig, digest, save, read, write, local_rig, probe
from phase110_action import intervene, FIELDS

OUT = ROOT/'results/phase10-action-v1'
SETS = {'pilot':(7101000,8), 'train':(7111000,80), 'val':(7121000,24), 'test':(7131000,30)}
SOURCE = ('action','mixed','explore')
DEFAULT = 'all-stock-normal'


def lock():
    return dict(source={k:digest(ROOT/'research'/f'phase110_{k}.py') for k in SOURCE},
                reference='c32e900049d74a014859bd2b53d9a5ebf88e199b', seeds=SETS,
                decision='first two clear arm_view candidates by stock score at initial HOME',
                detector=json.loads((PREVIOUS/'lock.json').read_text())['detector'],
                steps=18000, success='hold, verified, seated60, HOME15 and Strict',
                negative='unavailable actions have no outcome',
                test='all valid scenes, never train on test or pilot')


def allocate(root, split):
    if split == 'test':
        assert (OUT/'freeze.json').is_file()
    first, n = SETS[split]
    z=open_rig(root/('layout_'+split),root/'weights/depth.joblib')
    history={k:set() for k in ('seed','scene','initial')}
    for source in [PREVIOUS/'draws.csv',*MODELS.glob('*_draws.csv'),*OUT.glob('*_draws.csv'),
                   ROOT/'results/phase10-shade-v1/paired.csv',ROOT/'results/phase10-clearance-v1/paired.csv']:
        if source==OUT/f'{split}_draws.csv':
            continue
        for r in read(source):
            for k in history:
                history[k].add(r.get(k,''))
    rows=[]
    with local_rig(z,True) as (t,_,_,_):
        for slot in range(n):
            for retry in range(20):
                row=probe(t, first+slot+100*retry)
                for k in history:
                    assert str(row[k]) not in history[k]
                    history[k].add(str(row[k]))
                rows.append(dict(split=split,slot=slot,retry=retry,**row))
                if row['accepted']:
                    break
            else:
                raise RuntimeError('initial overlap')
    write(OUT/f'{split}_draws.csv',rows)
    print(split,'draws',len(rows),'valid',n,flush=True)


def fixed(i):
    return lambda x:(i, ('',''))


def initialize(root,split):
    global WORK, RIG
    WORK=root/split/'rig'/str(mp.current_process()._identity[0])
    open_rig(WORK,root/'weights/depth.joblib')
    from phase109_gaprun import post
    import sklearn
    assert sklearn.__version__=='1.6.1'
    post.torch.set_num_threads(1)
    import multiprocessing.util
    resources=ExitStack()
    RIG=resources.enter_context(post.old.rig())
    multiprocessing.util.Finalize(None,resources.close,exitpriority=10)


def rollout(root, data, arm, policy):
    from phase109_gaprun import post
    from phase109_shadepair import Pair
    from phase109_sim import worker
    from phase09_multi_reach import robot_ids
    from phase110_mixed import mixed
    import phase109_span as span
    seed,split=int(data['seed']),data['split']
    dst=root/split/'trials'/str(seed)/arm
    marker=dst/'done.json'
    if marker.exists():
        info=json.loads(marker.read_text())
        assert info['lock']==digest(OUT/('pilot_protocol.json' if split=='pilot' else 'lock.json'))
        assert all(digest(dst/(k+'.csv'))==h for k,h in info['source'].items())
        return read(dst/'sensing.csv')
    dst.mkdir(exist_ok=True,parents=True)
    item=dict(seed=seed,group='both',scene=data['scene'],initial=data['initial'],split='diagnostic')
    ref=dict(track=f'both_{seed}_pilot',scene=item['scene'],initial=item['initial'])
    export=post.old.ledger.Capture.export
    def audited(tape,row,ev,**kwargs):
        t=tape.t
        ids=np.asarray(tape.contacts).reshape(-1,10)[:,1:3].astype(int)
        contacts=np.isin(ids,robot_ids(t.m)).any(1)&np.isin(ids,t.geoms[row['shape']]).any(1)
        row['robot_wall']=int(contacts.sum())
        for k,x in [('ctrl',tape.actions),('q',tape.phys['q'])]:
            row[k+'_sha']=sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()
        return export(tape,row,ev,**kwargs)
    class Screen(Pair):
        def observed(self, **values):
            if (self.c.state=='ESTIMATE_POSE' and 'anchor' in values
                    and not any(x['kind']=='action_choice' for x in self.audit)):
                from phase09_gates_control import Stop
                raise Stop('screen_only')
            return super().observed(**values)
    start=perf_counter()
    with ExitStack() as stack:
        if arm!='legacy':
            stack.enter_context(mixed())
            stack.enter_context(intervene(policy))
        stack.enter_context(patch.object(post.old,'rig',lambda: nullcontext(RIG)))
        stack.enter_context(patch.object(post,'OUT',dst))
        stack.enter_context(patch.object(post,'Path',lambda x:dst/'raw' if x=='/kaggle/temp/post109' else Path(x)))
        stack.enter_context(patch.object(post.old.ledger.Capture,'export',audited))
        stack.enter_context(patch.object(span,'Span',Screen if split in ('train','val') else Pair))
        rec,=worker([(item,ref,DEFAULT)])
    row,=rec['trials']
    if row['shape']=='square_bin':
        rec['audit'][0]['box_wall_lower_mm']=''
    rec['audit'][0]['robot_bin_contacts']=row['robot_wall']
    for k,v in rec.items():
        write(dst/(k+'.csv'),v)
    elapsed=perf_counter()-start
    if row['robot_wall'] or any(int(row[k] or 0) for k in ('collision','drop','wrong','unexpected','recontact')):
        raise RuntimeError(f'incident {seed} {arm}')
    save(marker,dict(seed=seed,arm=arm,lock=digest(OUT/('pilot_protocol.json' if split=='pilot' else 'lock.json')),seconds=elapsed,
                     source={k:digest(dst/(k+'.csv')) for k in rec}))
    print('DONE',seed,arm,row['stop'],row['reason'],row['recovered'],round(elapsed,1),flush=True)
    return read(dst/'sensing.csv')


def run(root,data):
    split=data['split']
    events=rollout(root,data,'rule',fixed(0))
    options=[e for e in events if e['kind']=='action_choice']
    if options:
        other=rollout(root,data,'alternate',fixed(1))
        alt=[e for e in other if e['kind']=='action_choice']
        assert len(alt)==len(options)==2
        for i,(a,b) in enumerate(zip(options,alt)):
            assert a['picked']==str(1-i) and b['picked']==str(i)
            assert all(a[k]==b[k] for k in (*FIELDS,'angle','rule_score'))
    return int(bool(options))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('split',choices=SETS)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--mode',choices=('allocate','run'),default='run')
    args=parser.parse_args()
    root=args.root.resolve()
    split=args.split
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=OUT/'lock.json'
    if split=='test' and args.mode=='run':
        raise ValueError('use phase110_evaluate for locked test')
    if split=='pilot' and not (OUT/'pilot_protocol.json').exists():
        save(OUT/'pilot_protocol.json',lock())
    if split=='train' and not protocol.exists():
        save(protocol,lock())
    if split!='pilot' and protocol.exists():
        assert json.loads(protocol.read_text())==json.loads(json.dumps(lock()))
    if args.mode=='allocate':
        return allocate(root,split)
    rows=[r for r in read(OUT/f'{split}_draws.csv') if int(r['accepted'])]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn'),
                             initializer=initialize,initargs=(root,split)) as pool:
        futures=[pool.submit(run,root,r) for r in rows]
        print('eligible',sum(f.result() for f in as_completed(futures)),flush=True)


if __name__=='__main__':
    main()
