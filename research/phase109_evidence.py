"""Private CPU only. Export numerical evidence, never sensors, simulator state or weights."""
import json,csv,sys
from hashlib import sha256
from pathlib import Path
import numpy as np

INPUT=Path('/kaggle/input')
OUT=Path('/kaggle/working')
def read(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def table(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
def check(path,expected):
    h=sha256(path.read_bytes()).hexdigest()
    if h!=expected: raise ValueError((path,h,expected))
    return h

def mounts():
    pins=json.loads(Path('pins.json').read_bytes())
    roots={}
    for key,item in [('region','depth.joblib'),('gpu','scale_gpu.json'),('zo-bank','turn-4821000-minus_turn.npz'),
                     ('zo-proof','zo-proof-4843002-C')]:
        path,=INPUT.rglob(item)
        root=path.parent if key!='zo-proof' else path.parent.parent
        roots[key]=root
        print('read only',key,root,flush=True)
        for name,h in pins[key].items(): check(root/name,h)
    from phase09_scene_view import DEPTH_SHA,load
    pins['region']['depth.joblib']=check(roots['region']/'depth.joblib',DEPTH_SHA)
    _,sigma,th=load()
    pins['verified_classes']=len(sigma)
    print('load OK',len(sigma),th,flush=True)
    save('mounts.json',pins)
    return pins,roots

def proof(pins,root):
    from phase09_expert_pack import unpack
    rows=[]
    receipts=[]
    for rec in read(root/'receipts.csv'):
        if rec['track'] not in pins['tracks']: continue
        base=root/rec['path']
        check(base/'index.json',rec['index'])
        check(base/'payload.zst',rec['payload'])
        data=dict(unpack(base))
        assert sha256(data['manifest.json']).hexdigest()==rec['manifest']
        events=[json.loads(line) for line in data['plans.jsonl'].splitlines()]
        plans=[x['data'] for x in events if x['kind']=='candidate' and x['data'].get('reason')=='carry_envelope']
        print(rec['track'],len(plans),list(plans[0]) if plans else [],flush=True)
        receipts.append(dict(track=rec['track'],index=rec['index'],payload=rec['payload'],manifest=rec['manifest'],
                             files=len(data),candidates=len(plans),channels=[k for k in data if k.endswith('jsonl')]))
        for v in plans:
            q=data[v['motion']]['q']
            for o in v.get('place_options',[]):
                info=o['path']
                rows.append(dict(track=rec['track'],rank=v['rank'],original=v['reason'],prefix_frames=len(q),
                          prefix_sha=sha256(q.tobytes()).hexdigest(),offset_mm=round(o['offset']*1000),
                          **{k:x for k,x in info.items() if isinstance(x,(int,str,float))}))
    save('proof.json',receipts)
    table('offsets.csv',rows)
    print('offsets',len(rows),flush=True)

def bank(root):
    scenes=read(root/'scenes.csv')
    paths=[]
    count=0
    for s in scenes:
        path=root/'zone'/s['seed']/'sensor.npz'
        check(path,s['sensor'])
        with np.load(path) as z:
            assert sha256(z['restore'].tobytes()).hexdigest()==s['parent']
            if not count: print('fields',z.files,flush=True)
        count+=1
    for r in read(root/'choices.csv'):
        if r['mode']!='original' or r['issued']!='1': continue
        f=root/('turn-'+r['seed']+'-'+r['action']+'.npz')
        check(f,r['sha'])
        with np.load(f,allow_pickle=False) as z:
            q=z['q']
            assert len(q)==int(r['steps'])
            ticks=np.ceil(len(q)*np.array([.25,.5,.75])).astype(int)-1
            paths.append(dict(seed=r['seed'],action=r['action'],success=r['success'],steps=len(q),
              qsha=sha256(q.tobytes()).hexdigest(),knots_sha=sha256(q[ticks,:5].tobytes()).hexdigest(),
              cmd_sha=sha256(z['commands'].tobytes()).hexdigest()))
    table('archive.csv',paths)
    save('verified.json',dict(sensors=count,turns=len(paths)))
    assert count==648 and len(paths)==928

if __name__=='__main__':
    pins,roots=mounts()
    proof(pins,roots['zo-proof'])
    bank(roots['zo-bank'])
