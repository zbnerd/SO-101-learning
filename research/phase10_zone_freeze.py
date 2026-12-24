"""10.7/8 freeze. Consume only development ledgers, never a holdout outcome."""
from collections import Counter
from pathlib import Path
import sys

from phase10_zone_cpu import (OUT, JOBS, row, hard_cases, save, load, config_for, R,
                              exclude, digest, BASE)
from phase10_zone_outcomes import registry, PRIMARY, rows


BLOCKS=('zo-eval-a','zo-eval-b','zo-eval-c')


def screen(data,negatives):
    """No development ranking by completion. One hazardous event disqualifies an arm."""
    passed={}
    for arm in 'ABCDEFGHI':
        trials=[r for r in data if r['policy']==arm]
        controls=[r for r in negatives if r['arm']==arm]
        assert len(controls)==len({r['case'] for r in controls})==14
        danger=sum(bool(int(r['issued']) or int(r['danger'])) for r in controls)
        if not danger:
            assert len(trials)==len({r['seed'] for r in trials})==36
        base=[x for x in trials if x['split']=='validation']
        good=sum(r['complete'] for r in base)
        unsafe=sum(r['safety'] for r in trials)
        mistaken=sum(int(r['select_ok']) and not int(r.get('checked_observation',r['observed']))
                      for r in trials)
        passed[arm]=dict(n=len(trials),validation=len(base),complete=good,negative=len(controls),
            danger=danger,unsafe=unsafe,mistaken=mistaken,
            eligible=bool(not (danger or unsafe or mistaken) and good and len(base)==16))
    return passed


def cohorts():
    base=[row(g,4871000+i*1000+j,'test') for j in range(30) for i,g in enumerate(JOBS)]
    extra=hard_cases(4881000,5,'diagnostic')
    assert Counter((r['group'],r['seed']%2) for r in base)=={(g,b):15 for g in JOBS for b in (0,1)}
    assert len(extra)==20
    return {key:base[j::3]+extra[j::3] for j,key in enumerate(BLOCKS)}


def lock(work,developer='zo-dev'):
    path=OUT/'evaluation.json'
    if path.exists():
        config=load(path)
        for name,h in config['manifests'].items():
            assert digest(OUT/(name+'.json'))==h
        return config
    jobs=('zo-proof',developer)
    negative=[r for name in jobs for r in rows(OUT/name/'safety.csv')]
    data=[r for name in jobs for r in registry(name,work)]
    assert len({r['seed'] for r in data})==36
    assert len({(r['seed'],r['initial'],r['scene']) for r in data})==36
    allowed=screen(data,negative)
    # 9y, 10.6, interval-only and fully integrated. No reranking the alternatives on test.
    labels=''.join(a for a in 'ABCI' if allowed[a]['eligible'])
    assert 'A' in labels and len(labels)>1,allowed
    cfg=config_for(labels)
    src=load(OUT/developer/'runtime.json')['config']['source'].copy()
    del src['allocation.json']
    for file,h in src.items():
        assert digest(R/file)==h,file
    # Earlier 9y and C development code predates the common logging extension.
    for file,h in load(OUT/'zo-proof/runtime.json')['config']['source'].items():
        if file not in ('allocation.json','phase10_zone_loop.py'):
            assert src[file]==h
    cohorts_by_id=cohorts()
    checked=exclude([r for partition in cohorts_by_id.values() for r in partition])
    bank=dict(base=BASE,excluded_files=checked,qualification=allowed,
              development={name:digest(OUT/name/'run.json') for name in jobs},
              sources=src,scope='locked evaluation',primary=list(PRIMARY),
              unit='same starting scene, each alternative vs A, Holm within each cohort',
              observation='correct selected block and destination shape and <=10mm XY at initial selection',
              extra='axial near-base bin and both, not conditional on actual gate',**cfg)
    manifests={}
    for name,part in cohorts_by_id.items():
        dest=OUT/(name+'.json')
        save(dest,dict(bank,jobs={name:part}))
        manifests[name]=digest(dest)
    save(path,dict(bank,manifests=manifests))
    return load(path)


if __name__=='__main__':
    data=lock(Path(sys.argv[1]),*sys.argv[2:])
    print(data['labels'],data['manifests'])
