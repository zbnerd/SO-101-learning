"""Read-only reconciliation of episode blocks after the controller has terminated."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np

from phase09_expert_pack import unpack
from phase109_pairscore import floor_checks, INCIDENTS
from phase109_recovery_score import read, write, save
from phase110_layouts import OUT, digest
from phase110_roll import identity, ARMS

MILESTONES = ('selected','plan','hold','transfer','fresh','lower','verified','seated60',
              'home15','complete','strict_complete','recovered')


def summary(flags):
    flags = np.asarray(flags,bool).reshape(-1,4)
    n = len(flags)
    def onset(bit,frames,start=0):
        count = 0
        for i in range(start,n):
            count = count+1 if flags[i,bit] else 0
            if count==frames:
                return i
        return -1
    hold = onset(1,60)
    stable = onset(2,60,hold+1) if hold>=0 else -1
    return dict(hold=int(hold>=0),seated60=int(n>=60 and flags[-60:,2].all()),
                home15=int(n>=15 and flags[-15:,3].all()),stable_frame=stable)


def block(dst,row,receipt):
    folder = dst/receipt['path']
    assert digest(folder/'index.json')==receipt['index']
    assert digest(folder/'payload.zst')==receipt['payload']
    entries = dict(unpack(folder))
    assert sha256(entries['manifest.json']).hexdigest()==receipt['manifest']
    manifest = json.loads(entries['manifest.json'])
    assert manifest['scene']==row['scene'] and int(manifest['seed'])==int(row['seed'])
    assert manifest['weight']==identity()['detector']['depth.joblib']
    assert int(receipt['exact'])==int(receipt['comparisons'])==manifest['comparisons']==manifest['exact']
    n = int(row['steps'])
    assert n==manifest['physics']==int(receipt['samples'])==20*int(row['frames'])<=18000
    phys = entries['sensor/physics.npz']
    for key in ('ctrl','q'):
        a = phys[key]
        assert len(a)==n and np.isfinite(a).all()
        assert sha256(a.astype('<f8').tobytes()).hexdigest()==row[key+'_sha']
    flags = entries['labels/audit.npz']['flags']
    assert len(flags)==int(row['frames'])
    for key,value in summary(flags).items():
        assert int(row[key])==value,(row['seed'],key,row[key],value)
    return manifest['packets']


def trial(path,seed,arm):
    marker, = (path/'worker').glob('*/'+arm+'/'+str(seed)+'.json')
    folder = marker.parent
    meta = json.loads(marker.read_bytes())
    assert meta['seed']==seed and meta['method']==arm and meta['lock']==digest(OUT/'lock.json')
    tables = {}
    for key,h in meta['source'].items():
        table = folder/f'{seed}-{key}.csv'
        assert digest(table)==h
        tables[key]=read(table)
    row, = tables['trials']
    receipt, = tables['receipts']
    audit, = tables['audit']
    assert row['states'].split('|')==[e['state'] for e in tables['stages']]
    assert row['group']=='both' and row['mode']=='all-stock-normal'
    assert int(audit['robot_bin_contacts'])==int(row['robot_wall'])
    assert int(audit['samples'])==int(row['steps'])
    count = block(folder,row,receipt)
    events = tables['sensing']
    for event in events:
        if event['kind']=='first' and event.get('required_mm'):
            expected=max(105,float(event['measured_r_mm']))+13+float(event['sigma_mm'])
            assert abs(float(event['required_mm'])-expected)<1e-6
    safety = floor_checks(row,events)
    picks = [v for v in events if v['kind']=='view_pick']
    candidates = [v for v in events if v['kind']=='view_score']
    if picks:
        pick, = picks
        assert int(pick['tick'])==0 and pick['phase']=='OBSERVE' and pick['policy']==arm
        assert int(pick['candidates'])==len(candidates)>=2 and arm!='base'
        for c in candidates:
            agree = 1-abs(float(c['p_top'])-float(c['p_dual'])) if arm=='learned' else 1
            assert abs(int(c['pixels'])*agree-float(c['utility']))<1e-8
        assert pick['camera']==max(candidates,key=lambda x:float(x['utility']))['camera']
    else:
        assert not candidates
        pick = {}
    ok = int(all(int(row[k]) for k in ('hold','seated60','verified','home15','home','strict_complete')))
    assert ok==int(row['recovered'])
    if ok:
        assert int(row['complete']) and row['stop']=='COMPLETE' and safety
    result = dict(method=arm,seed=seed,shape=row['shape'],scene=row['scene'],initial=row['initial'],
                  scored=int(bool(picks)),camera=pick.get('camera','stock'),changed=int(pick.get('changed',0)),
                  pick_ms=pick.get('wall_ms',''),stop=row['stop'],failure=row['failure'],
                  reason=row['reason'] if row['stop']!='COMPLETE' else 'COMPLETE',veto=row['veto'],
                  moved=int(int(row['steps'])>0),frames=int(row['frames']),steps=int(row['steps']),
                  sim_s=float(row['sim_s']),wall_s=float(row['wall_s']),total_s=meta['seconds'],
                  **{k:int(row[k] or 0) for k in (*MILESTONES,*INCIDENTS,'robot_wall')},
                  peak_load_n=row['peak_load_n'],peak_pad_n=row['peak_pad_n'],
                  ctrl_sha=row['ctrl_sha'],q_sha=row['q_sha'],**safety)
    entries = dict(trials=[result],receipts=[dict(method=arm,seed=seed,packets=count,**receipt)])
    for k in ('stages','sensing','options','returns','audit'):
        entries[k]=[]
        for v in tables[k]:
            # Keep the existing planner's method separate from the camera condition.
            event = dict(v)
            if 'method' in event:
                event['source_method'] = event.pop('method')
            assert not event.get('seed') or int(event['seed'])==seed
            entries[k].append(dict(event,method=arm,seed=seed))
    return entries


def pairs(trials):
    bycase = {(int(x['seed']),x['method']):x for x in trials}
    assert len(bycase)==len(trials)
    output = []
    for x in json.loads((OUT/'fixtures.json').read_bytes())['items']:
        rows = [bycase.pop((x['seed'],a)) for a in ARMS]
        assert all(r['initial']==x['initial'] and r['scene']==x['scene'] for r in rows)
        assert len({r['shape'] for r in rows})==1
        a,b,c = rows
        row = dict(seed=x['seed'],shape=a['shape'],scene=x['scene'],initial=x['initial'])
        for v in rows:
            for key in ('reason','moved','scored','camera','changed','hold','verified','seated60',
                        'home15','strict_complete','recovered'):
                row[v['method']+'_'+key] = v[key]
        for k,m,n in [('base_geometry',a,b),('base_learned',a,c),('geometry_learned',b,c)]:
            row[k+'_delta'] = int(n['recovered'])-int(m['recovered'])
            row[k+'_same_ctrl'] = int(n['ctrl_sha']==m['ctrl_sha'])
            row[k+'_same_q'] = int(n['q_sha']==m['q_sha'])
        output.append(row)
    assert not bycase
    return output


def aggregate(trials,paired):
    rows = []
    for shape in ('all','round_bin','square_bin'):
        for arm in ARMS:
            s = [r for r in trials if r['method']==arm and shape in ('all',r['shape'])]
            n=len(s)
            total={k:sum(int(r[k]) for r in s) for k in
                   ('scored','changed','moved',*MILESTONES,*INCIDENTS,'robot_wall','steps')}
            p=total['recovered']/n
            z=1.959963984540054
            width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
            low,high=[(p+z*z/(2*n)+d)/(1+z*z/n) for d in (-width,width)]
            deltas=Counter(int(r['base_'+arm+'_delta']) for r in paired if
                           arm!='base' and shape in ('all',r['shape']))
            rows.append(dict(shape=shape,method=arm,n=n,**total,rate=p,low95=low,high95=high,
                             gains=deltas[1],losses=deltas[-1],
                             wall_s=sum(float(r['wall_s']) for r in s)))
    return rows


def collect(path):
    assert json.loads((OUT/'lock.json').read_bytes())==json.loads(json.dumps(identity()))
    rows = {}
    for x in json.loads((OUT/'fixtures.json').read_bytes())['items']:
        for arm in ARMS:
            for k,data in trial(path,x['seed'],arm).items():
                rows.setdefault(k,[]).extend(data)
    rows['paired'] = pairs(rows['trials'])
    rows['summary'] = aggregate(rows['trials'],rows['paired'])
    for name,group in rows.items():
        write(OUT/(name+'.csv'),group)
    import sklearn,torch,scipy,mujoco
    save(OUT/'execution.json',dict(engine='Cloud CPU',python=platform.python_version(),numpy=np.__version__,
         torch=str(torch.__version__),sklearn=sklearn.__version__,scipy=scipy.__version__,mujoco=mujoco.__version__,
         lock=digest(OUT/'lock.json'),detector=digest(path/'weights/depth.joblib'),
         detector_source='geekdele/so101-phase09-region-test/1',metrics={name+'.csv':digest(OUT/(name+'.csv')) for name in rows}))
    for r in rows['summary']:
        print(r['shape'],r['method'],r['recovered'],r['n'],r['gains'],r['losses'])


if __name__=='__main__':
    collect(Path(sys.argv[1]).resolve())
