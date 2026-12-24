"""Summarize the pinned manual training session and its read-only CPU audit."""
from collections import Counter,defaultdict
from statistics import mean
import sys

import numpy as np
from phase10_zone_models import verified
from phase10_zone_report import rows,write,digest,load,save,OUT,FIG,SUMMARY


def report(job):
    root,_=verified(job)
    runtime=load(root/'runtime.json')
    saved=load(OUT/'zo-dual-v2.json')
    assert runtime['cfg']['training']==saved['settings']['training']==load(OUT/'zo-fit/runtime.json')['training']
    shots=rows(root/'snapshots.csv')
    assert len(shots)==len({x['sha'] for x in shots})==16
    assert all(int(x['rank_states'])==2 and int(x['optimizer_step'])==int(x['epoch'])*2 for x in shots)
    seq=rows(root/'curves.csv')
    opts=rows(root/'scores.csv')
    assert len(seq)==240 and [int(x['done']) for x in seq]==list(range(1,241))
    assert len(opts)==160 and len({(x['name'],x['draw'],x['k']) for x in opts})==160
    assert all(x['issued']=='0' and int(x['positive_labels'])==77 for x in opts)
    assert all(np.isfinite(float(x['loss'])) and np.isfinite(float(x['validation'])) for x in seq)
    lines=[]
    results=[]
    for j in runtime['cfg']['jobs']:
        keys=[x for x in seq if x['config']==j['name']]
        assert [int(x['epoch']) for x in keys]==list(range(1,31))
        assert sorted(int(x['epoch']) for x in shots if x['name']==j['name'])==[29,30]
        lines.append(dict(**j,initial_train=keys[0]['loss'],train=keys[-1]['loss'],
                 initial_val=keys[0]['validation'],val=keys[-1]['validation'],peak=keys[-1]['average_peak_mib']))
        for k in (4,8,16,32):
            values=[x for x in opts if x['name']==j['name'] and int(x['k'])==k]
            assert len(values)==5
            results.append(dict(**j,k=k,rmse_rad=mean(float(x['mean_nearest_rmse_rad']) for x in values),
                                 distinct=mean(float(x['mean_unique']) for x in values)))
    write(SUMMARY/'ddp_training.csv',lines)
    write(SUMMARY/'ddp_candidates.csv',results)
    save(SUMMARY/'dual.json',dict(curves=lines,endpoints=results,states=runtime['states'],job=job,
         bytes=sum(int(x['size']) for x in shots),raw=digest(root/'run.json')))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,panels=plt.subplots(2,4,figsize=(14,6),layout='constrained')
    for cell,kind in enumerate(dict.fromkeys(r['kind'] for r in results)):
        ax,bottom=panels[:,cell]
        for seed,color in [(811,'#235c93'),(821,'#cb5d23')]:
            data=[r for r in results if r['seed']==seed and r['kind']==kind]
            name=data[0]['name']
            curve=[x for x in seq if x['config']==name]
            for y,ls in [('loss','-'),('validation','--')]:
                ax.plot(range(1,31),[float(x[y]) for x in curve],color=color,ls=ls,lw=1.3,label=f'{seed} {y}')
            bottom.plot(range(4),[x['rmse_rad'] for x in data],color=color,marker='o')
        bottom.set_xticks(range(4),[4,8,16,32])
        ax.set_title(kind)
        bottom.set_xlabel('K proposed')
        for p in (ax,bottom):
            p.spines[['top','right']].set_visible(False)
            p.grid(axis='y',alpha=.18)
    panels[0,0].set_ylabel('Loss by epoch (per objective)')
    panels[0,0].legend(fontsize=7)
    panels[1,0].set_ylabel('Nearest joint RMSE (rad)')
    fig.suptitle('Dual T4 · 77 positive validation labels · proposal proximity only')
    fig.savefig(FIG/'dual.png',dpi=150)
    plt.close(fig)
    print(runtime['states'],sum(int(x['size']) for x in shots))
    for r in results:
        if r['k'] in [4,32]:
            print(r['kind'],r['seed'],r['k'],round(r['rmse_rad'],4),round(r['distinct'],1))


if __name__=='__main__':
    report(sys.argv[1])
