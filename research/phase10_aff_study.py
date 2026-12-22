"""Precommit the four comparisons before accessing the new independent outcomes."""
import sys
from pathlib import Path
from collections import Counter
from phase10_aff_cpu import OUT, R, FROZEN, code, check, build, row, JOBS, load, save, digest
from phase10_rpl_draft import create
from phase10_aff_collect import rows

MODULES=['phase09_real_models','phase10_aff_decide','phase10_aff_metrics','phase10_aff_train']
FIT=['aff-data-'+i for i in 'abc']+['aff-hard']
EVAL=['aff-test-'+i for i in 'abc']
BC='geekdele/so101-bc-act-4367-offline/2'


def scripts():
    return {m:digest(R/(m+'.py')) for m in MODULES}


def training(work,job):
    testing=job=='aff-score'
    names=EVAL if testing else FIT
    cards=[load(OUT/name/'run.json') for name in names]
    inputs=[x['id']+'/'+str(x['version']) for x in cards]+[BC]
    cfg=dict(inputs=[c['sha256'] for c in cards],method='logistic',
             bc=load(OUT.parent/'phase09-pair-v1/weights.json')['bc_real4367']['resume'],count=120 if testing else 524)
    if testing:
        f=load(OUT/'freeze.json')
        assert scripts()==f['modules']
        cfg.update(weights=f['weight'],freeze=digest(OUT/'freeze.json'))
        inputs.append(f['model_input'])
    create(work/job,job,cfg,MODULES,inputs,title='행동별 확률과 다단계 복구')
    target=next((work/job).glob('*.ipynb'))
    nb=load(target)
    nb['cells'][0]['source']='# Phase 10.5·10.6 · '+('동결된 관측 정책 독립 비교' if testing else
        '관측 행동별 성공과 비용 학습\nTrain 400장면으로만 적합하고 검증 100장면과 난조건 24장면을 분리한다.')
    save(target,nb)


def live():
    report=load(OUT/'aff-fit/runtime.json')
    cfg=load(OUT/'allocation.json')
    assert report['fit']==400 and report['config']['sources']==scripts()
    assert not any(x['wrong'] for x in report['output'].values())
    receipt=load(OUT/'aff-fit/run.json')
    save(OUT/'live.json',dict(base=FROZEN,weight=report['model'],method='logistic',modules=scripts(),
        live=digest(R/'phase10_aff_live.py'),sources=code(),model_input=receipt['id']+'/'+str(receipt['version']),
        jobs={'aff-live':cfg['jobs']['aff-probe']}))


def freeze():
    target=OUT/'freeze.json'
    if target.exists():
        raise FileExistsError(target)
    fit=OUT/'aff-fit'
    card=load(fit/'runtime.json')
    receipt=load(fit/'run.json')
    assert card['fit']==400 and card['config']['sources']==scripts()
    assert card['config']['method']=='logistic'
    assert 'affordance.joblib' in receipt['outputs']
    controls={}
    for part,n in [('validation',100),('diagnostic',24)]:
        scores=rows(fit/(part+'_policies.csv'))
        assert Counter(r['policy'] for r in scores)=={k:n for k in ('rule4','B','C','D','E','rule_repeat','repeat')}
        assert all(r['wrong_target']==r['dispatch']=='0' and int(r['options'])<=3 for r in scores)
        controls[part]=dict(scenes=n,wrong=0,dispatch=0,sha=digest(fit/(part+'_policies.csv')))
    for job in FIT[:3]:
        assert all(not x['latched'] and x['wrong']=='0' for x in rows(OUT/job/'baseline.csv'))
    spec=load(OUT/'allocation.json')
    assert spec['sources']==code()
    validation=rows(OUT/'aff-live/live.csv')
    assert len(validation)==8 and all(x['wrong']==x['dispatch']=='0' for x in validation)
    assert any(x['success']=='1' for x in validation)
    live_cfg=load(OUT/'live.json')
    assert live_cfg['weight']==card['model'] and live_cfg['live']==digest(R/'phase10_aff_live.py')
    tests=[row(g,4641000+i*1000+j,'test') for j in range(30) for i,g in enumerate(JOBS)]
    prior=check(tests)
    for key in ('seed','scene'):
        assert not {r[key] for r in tests}&{r[key] for data in spec['jobs'].values() for r in data}
    save(target,dict(base=FROZEN,allocation=digest(OUT/'allocation.json'),modules=scripts(),sources=code(),
        weight=card['model'],model_input=receipt['id']+'/'+str(receipt['version']),controls=controls,
        prior=prior,live=live_cfg['live'],probe=digest(OUT/'aff-live/live.csv'),method='logistic',history='extra trees, latest measured reply, without replacement',
        labels=['A','rule4','B','C','D','rule_repeat','repeat','E'],primary='success',
        contrasts=['rule4:B','rule4:C','B:D','C:D','D:repeat','repeat:E','rule_repeat:E','A:E'],
        max_requests=3,scope='observation only, no clearance to move',hz=[600,30],deadline=30,
        jobs={job:[r for i,r in enumerate(tests) if i//8%3==k] for k,job in enumerate(EVAL)}))


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze()
    elif sys.argv[1]=='live':
        live()
    else:
        training(Path(sys.argv[1]),sys.argv[2])
