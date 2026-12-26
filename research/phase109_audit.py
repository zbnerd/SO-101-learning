#!/usr/bin/env python3
"""SO-101 audit for 17c4a4b. Python 3.10+, NumPy. No network, robot, training or simulator.
Run from repository root: python research/phase109_audit.py
Run in this bundle: python research/phase109_audit.py --bundle
For an additional complete collection, supply --choices <CSV> instead.
Use --output <new folder> to save the matrix and a JSON report.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv, argparse, json
import numpy as np

ACTIONS = ['minus_turn','plus_turn','adapt_turn','shoulder']+['sample'+str(i) for i in range(4)]
CONSTANT = ['minus_turn','plus_turn','shoulder']
HOME = np.array([0.,-1.03,1.03,.60,.047])
KS = [4,8,16,32]

def read(file):
    with Path(file).open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def require(test, detail):
    if not test:
        raise ValueError(detail)

def kmeans(x,k,seed=803,starts=32):
    """k-means++ / Lloyd. Select restart by training SSE only, no validation tuning."""
    rng=np.random.default_rng(seed)
    best=np.inf
    for _ in range(starts):
        c=[x[rng.integers(len(x))]]
        d=np.full(len(x),np.inf)
        while len(c)<k:
            d=np.minimum(d,np.sum((x-c[-1])**2,axis=1))
            c.append(x[rng.choice(len(x),p=d/d.sum())])
        c=np.array(c)
        for _ in range(200):
            idx=((x[:,None]-c[None])**2).sum(-1).argmin(1)
            new=np.array([x[idx==i].mean(0) if (idx==i).any() else c[i] for i in range(k)])
            if np.max(np.abs(new-c))<1e-11:
                c=new
                break
            c=new
        score=((x[:,None]-c[None])**2).sum(-1).min(1).sum()
        if score<best:
            best,chosen=score,c.copy()
    return chosen

def endpoint(r):
    return np.asarray(json.loads(r['q_end']),dtype=float)[:5]-HOME

def quality(training,valid):
    tr=np.stack([endpoint(r) for r in training])
    v=np.stack([endpoint(r) for r in valid])
    seeds,rev=np.unique([r['seed'] for r in valid],return_inverse=True)
    _,inv=np.unique(v,axis=0,return_inverse=True)
    inv=inv.reshape(-1)
    minus=np.array([r['action']=='minus_turn' for r in valid])
    def metric(c):
        e=np.sqrt(((v[:,None,:]-c)**2).mean(-1)).min(-1)
        return dict(labels=float(e.mean()),minus=float(e[minus].mean()) if minus.any() else None,
                    other=float(e[~minus].mean()) if (~minus).any() else None,
                    per_scene=float(np.mean([e[rev==j].mean() for j in range(len(seeds))])),
                    per_distinct_endpoint=float(np.mean([e[inv==j].mean() for j in range(max(inv)+1)])))
    report={}
    # The two means use base yaw sign, not a scene feature. Zero-yaw actions omitted.
    if (tr[:,0]<0).any() and (tr[:,0]>0).any():
        report['two_sign_means']=metric(np.stack([tr[tr[:,0]<0].mean(0),tr[tr[:,0]>0].mean(0)]))
    fixed=np.unique([endpoint(r) for r in training if r['action']=='minus_turn'],axis=0)
    if len(fixed):
        report['minus_only']=metric(fixed)
    lo=np.array([-1.4,-.24,-.08,-.15,-.2])
    hi=np.array([1.4,.05,.26,.15,.2])
    for k in KS:
        if len(np.unique(tr,axis=0))>=k:
            report[f'kmeans_{k}']=metric(kmeans(tr,k))
        for method in ['resample','uniform']:
            # Per-scene candidate sets, repeated for every label in the same scene.
            entries=[]
            for seed in range(31,131):
                rng=np.random.default_rng(seed)
                cand=(tr[rng.integers(len(tr),size=(len(seeds),32))] if method=='resample'
                      else rng.uniform(lo,hi,size=(len(seeds),32,5)))
                entries.append(metric(cand[rev,:k,:]))
            report[f'{method}_{k}']={a:float(np.mean([e[a] for e in entries])) if entries[0][a] is not None else None for a in entries[0]}
    return report

def audit(rows):
    scenes=defaultdict(dict)
    positives=defaultdict(list)
    for r in rows:
        if r['mode']!='original' or r['split'] not in ('train','validation'):
            continue
        k,action=r['seed'],r['action']
        require(action in ACTIONS and action not in scenes[k],(k,action))
        require(r['eligible'] in ('0','1') and r['issued'] in ('0','1'),(k,action,'flags'))
        if r['issued']=='1':
            require(r['eligible']=='1' and r['gate']=='clear' and r['supervisor']=='dry_pass'
                    and int(r['steps'])>0,(k,action,'gate'))
            require(r['success'] in ('0','1',''),(k,action,'success'))
            status=r['success'] or '?'
        else:
            require(not r['success'] and int(r['steps'])==0,(k,action,'unexecuted'))
            status='?' if r['eligible']=='1' else 'X'
        if status=='1':
            positives[r['split']].append(r)
        scenes[k][action]=(status,r)
    require(len(scenes)==600 and all(set(v)==set(ACTIONS) for v in scenes.values()),'expected 600 x 8')
    matrix=[]
    for seed,records in sorted(scenes.items()):
        first=records[ACTIONS[0]][1]
        require(len({(r['split'],r['group']) for _,r in records.values()})==1,seed)
        matrix.append(dict(seed=seed,split=first['split'],group=first['group'],**{a:records[a][0] for a in ACTIONS}))
    result={}
    for split,n in [('train',500),('validation',100)]:
        m=[r for r in matrix if r['split']==split]
        require(len(m)==n,split)
        action={}
        for a in ACTIONS:
            c=Counter(r[a] for r in m)
            issued=sum(int(scenes[r['seed']][a][1]['issued']) for r in m)
            action[a]=dict(eligible=n-c['X'],issued=issued,ok=c['1'],failed=c['0'],unknown=c['?'],blocked=c['X'])
        def interval(names):
            return [sum(any(r[a] in states for a in names) for r in m) for states in ['1','1?']]
        result[split]=dict(scenes=n,counts=action,observed_successes=len(positives[split]),
              distinct_targets=len({tuple(endpoint(r)) for r in positives[split]}),
              constant3_oracle_bounds=interval(CONSTANT),first4_oracle_bounds=interval(ACTIONS[:4]),
              all8_oracle_bounds=interval(ACTIONS),
              at_least_one_unknown=sum(any(r[a]=='?' for a in ACTIONS) for r in m))
    for a in CONSTANT:
        require(len({tuple(endpoint(rows[a][1])) for rows in scenes.values()})==1, (a,'not constant'))
    chosen=max(CONSTANT,key=lambda a:result['train']['counts'][a]['ok'])
    complete=all(not result[s]['at_least_one_unknown'] for s in ('train','validation'))
    if complete:
        # Lock one constant pose on Train. Never use a validation winner as that policy.
        count=result['validation']['counts'][chosen]['ok']
        result['complete_matrix_comparison']=dict(train_selected_constant=chosen,validation_confirmed=count,
            extra_scenes_constant3=result['validation']['constant3_oracle_bounds'][0]-count,
            extra_scenes_first4=result['validation']['first4_oracle_bounds'][0]-count,
            extra_scenes_all8=result['validation']['all8_oracle_bounds'][0]-count,
            scope='Observation only. adapt_turn is conditional, sample indices do not denote a fixed pose.')
    else:
        result['complete_matrix_comparison']='Not identified. ? is unknown, X unavailable under original gate.'
    if positives['train'] and positives['validation']:
        result['best_of_k_rad']=quality(positives['train'],positives['validation'])
    return result,matrix

def jaw(rows):
    ans={}
    for kind in ('bc','act'):
        prev=total=part=0
        for r in rows:
            if r['model']!=kind: continue
            steps=int(r['frames'])-prev
            require(steps>0,kind)
            prev+=steps
            total+=6*steps*float(r['block_loss'])
            part+=steps*float(r['jaw'])
        require(prev==2465943,kind)
        ans[kind]=part/total
    return ans

def carry(changes,choices):
    cases={r['group']+'_'+r['seed']+'_'+r['arm']:r for r in changes if r['added']=='1' and r['arm']=='C'}
    counts=Counter(r['reason'] for r in choices if r['track'] in cases)
    return dict(recovered=len(cases),completed=sum(int(r['complete']) for r in cases.values()),
                final_reasons=dict(counts),tracks=sorted(cases))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',action='store_true')
    p.add_argument('--choices',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    root=Path('results/phase10-spatial-v1')
    src=Path(__file__).resolve().parent/'evidence'
    choices=args.choices or (src/'choices.csv' if args.bundle else root/'zo-bank/choices.csv')
    ans,matrix=audit(read(choices))
    if not args.choices:
        ans['jaw_fraction']=jaw(read(src/'training.csv' if args.bundle else Path('results/phase09-pair-v1/training.csv')))
        ans['transport']=carry(read(src/'proofchanges.csv' if args.bundle else root/'analysis/zo-proof_changes.csv'),
                               read(src/'proofchoices.csv' if args.bundle else root/'zo-proof/choices.csv'))
    doc=json.dumps(ans,ensure_ascii=False,allow_nan=False,indent=2)
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
        (args.output/'audit.json').write_text(doc+'\n',encoding='utf-8')
        with (args.output/'matrix.csv').open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(matrix[0]))
            w.writeheader()
            w.writerows(matrix)
    print(doc)
if __name__=='__main__':
    main()
