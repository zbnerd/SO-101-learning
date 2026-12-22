"""Extend the supplied ViewPolicy fixed-view split. Run only in Kaggle working."""
import json
from pathlib import Path
import hashlib
import numpy as np
import joblib
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from phase10_aff_metrics import comparison, tables, write


def audit(records, scores, directory, names, cfg):
    train, y, _ = records['train']
    x, actual, ids = records['valid']
    out = Path('/kaggle/working')
    assert out.is_dir() and len(ids)==24 and len(train)==80
    tree = ExtraTreesClassifier(n_estimators=256,min_samples_leaf=2,random_state=43,n_jobs=1)
    tree.fit(train, y)
    joblib.dump(tree, out/'extra.joblib')
    scores['trees'] = np.stack([v[:,1] for v in tree.predict_proba(x)],1)
    assert all(len(v)==4 for v in actual)
    ppo = cfg["ppo"]
    assert [r['seed'] for r in ppo]==ids
    rule = np.where(x[:,19]>0,0,1)
    fixed = {name:np.full(len(x),j) for j,name in enumerate(names)}
    fixed['guarded_rule'] = rule
    fixed['ppo_sparse43'] = np.array([cfg["requests"].index(r['action']) for r in ppo])
    assert np.array_equal(actual[np.arange(len(ids)),fixed['ppo_sparse43']], [r['hit'] for r in ppo])
    perf, paired, forecast = [], [], []
    for model in [*fixed, *scores]:
        p = scores.get(model)
        if p is None:
            rank = np.argsort(np.arange(4)!=fixed[model][:,None],kind='stable')
        else:
            rank = np.argsort(-p,axis=1,kind='stable')
            perf.extend(tables(actual,p,model,names))
        values = comparison(actual,rank,actual[:,0])
        if p is None:
            values.update(top2=None,top3=None)
        paired.append(dict(model=model,**values))
        for i, seed in enumerate(ids):
            for j, name in enumerate(names):
                forecast.append(dict(seed=seed,model=model,action=name,p=None if p is None else p[i,j],
                                     chosen=int(rank[i,0]==j),success=actual[i,j]))
    write(out/'quality.csv',perf)
    write(out/'selection.csv',paired)
    write(out/'forecast.csv',forecast)
    runtime=dict(**cfg,sklearn=sklearn.__version__,numpy=np.__version__,verified=True,
                 warnings=json.loads((directory/'metrics.json').read_text())['meta']['warnings'],
                 weights={str(q.relative_to(out)):hashlib.sha256(q.read_bytes()).hexdigest()
                          for q in out.rglob('*.joblib')})
    (out/'runtime.json').write_text(json.dumps(runtime,indent=2))
