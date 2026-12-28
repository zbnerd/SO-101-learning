"""Independent recount of frozen predictions and offline replacement consequences."""
import json
import numpy as np
from phase110_data import OUT, END, STEP, read, write


def audit(tag):
    frozen = json.loads((OUT/'freeze.json').read_bytes())
    scores = read(OUT/(tag+'_scores.csv'))
    result = []
    for task,model in frozen['chosen'].items():
        arm = task=='pan'
        data = read(OUT/(tag+('_pan.csv' if arm else '_floor.csv')))
        width = 8 if arm else 2
        def arr(k,dtype=float):
            return np.array([r[k] for r in data],dtype=dtype).reshape(-1,width)
        ids = arr('seed',int)
        assert (ids==ids[:,:1]).all() and len(set(ids[:,0]))==len(ids)
        if arm:
            assert np.allclose(arr('pan_rad'),END*STEP)
        gt = arr('contact' if arm else 'occupied',int).astype(bool)
        existing = task+('_nominal122' if arm else '_floor_rule')
        base = arr(existing,int).astype(bool)
        for row in [r for r in scores if r['task']==task and r['model']!='prior']:
            name = row['model']
            prob = arr(task+'_'+name,np.float32)
            assert abs(float(row['brier'])-np.mean((prob-gt)**2))<1e-6
            for prefix,cut in [('',.5),('val_',float(row['cut']))]:
                veto = prob>=cut
                assert int(row[prefix+'misses'])==(gt&~veto).sum()
                assert int(row[prefix+'false_stops'])==(veto&~gt).sum()
                assert int(row[prefix+'missed_scenes'])==(gt&~veto).any(1).sum()
        prob = arr(task+'_'+model,np.float32)
        for mode,cut in [('half',.5),('validation',frozen['cuts'][task+'_'+model])]:
            veto = prob>=cut
            row = dict(split=tag,task=task,network=model,mode=mode,n=gt.size,physical_clear=int((~gt).sum()),
                       base_clear=int((~base).sum()),base_miss=int((~base & gt).sum()),
                       safely_reopened=int((base&~veto&~gt).sum()),
                       unsafe_reopened=int((base&~veto & gt).sum()),
                       newly_refused_clear=int((~base&veto&~gt).sum()),
                       newly_caught=int((~base&veto & gt).sum()),
                       both_missed=int((~base&~veto & gt).sum()))
            if not arm:
                assert not gt[:,0].any() and gt[:,1].all()
                hidden = arr('changed_top',int)[:,0]==0
                if task=='dual':
                    hidden &= arr('changed_side',int)[:,0]==0
                assert np.allclose(prob[hidden,0],prob[hidden,1],atol=1e-5)
                row.update(hidden_pairs=int(hidden.sum()),pair_ceiling=gt.size-int(hidden.sum()),
                           hidden_missed=int((~veto[hidden,1]).sum()),
                           hidden_false_stops=int(veto[hidden,0].sum()),
                           visible_missed=int((~veto[~hidden,1]).sum()))
            result.append(row)
    return result


if __name__=='__main__':
    write(OUT/'counterfactual.csv',audit('val')+audit('test'))
