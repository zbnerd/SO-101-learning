"""Read-only comparison of collision steps after both new-seed runs."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from phase09_expert_pack import unpack
from phase109_evidence import INPUT,read,check,save,table


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def run():
    parents=json.loads(Path('parents.json').read_bytes())
    folders={sha256(p.read_bytes()).hexdigest():p.parent for p in INPUT.rglob('receipts.csv')}
    evidence=[]
    for job,data in parents.items():
        root=folders[data['files']['receipts.csv']]
        for k,h in data['files'].items():
            check(root/k,h)
        trials=read(root/'trials.csv')
        receipts={r['original']:r for r in read(root/'receipts.csv')}
        for row in trials:
            if int(row['seed']) not in data['seeds']:
                continue
            receipt=receipts[row['original']]
            block=root/receipt['path']
            check(block/'index.json',receipt['index'])
            check(block/'payload.zst',receipt['payload'])
            archive=dict(unpack(block))
            assert sha256(archive['manifest.json']).hexdigest()==receipt['manifest']
            physics=archive['sensor/physics.npz']
            n=len(physics['ctrl'])
            assert n==int(row['steps'])
            contacts=archive['truth/contact.npz']['samples']
            mapping=archive['truth/replay.npz']['geom_body']
            common=dict(job=job,seed=row['seed'],reason=row['reason'],steps=n,
                        ctrl_sha=digest(physics['ctrl']),q_sha=digest(physics['q']) if n else '',
                        map_sha=digest(mapping),payload=receipt['payload'])
            last=contacts[contacts[:,0]==n-1]
            if not len(last):
                evidence.append(common)
            for c in last:
                a,b=map(int,c[1:3])
                evidence.append(dict(common,step=int(c[0])+1,geom1=a,geom2=b,
                    body1=mapping[a],body2=mapping[b],signed_mm=c[-1]*1000))
    table('contact.csv',evidence)
    save('inputs.json',parents)


if __name__=='__main__':
    run()
