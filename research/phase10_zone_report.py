"""Analysis of verified Kaggle exports only. A shadow comparison cannot yield a task win."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import statistics
import sys
from phase10_zone_cpu import OUT, PRIOR, ROOT, load, save, digest
from phase10_aff_collect import rows
from phase09_gates_cpu import write

FIG=ROOT/'figures/phase10/spatial'
SUMMARY=OUT/'analysis'


def diagnose(name):
    root=OUT/name
    run=load(root/'run.json')
    for file,sha in run['sha256'].items():
        assert digest(root/file)==sha
    data=rows(root/'choices.csv')
    maps=rows(root/'maps.csv')
    scenes=rows(root/'scenes.csv')
    summary=[]
    scores=[]
    matrix=[]
    cases=[]
    group=defaultdict(dict)
    for r in data:
        group[r['seed'],r['action']][r['mode']]=r
    used=set()
    for (seed,action),arms in sorted(group.items()):
        ref=arms['original']
        if ref['gate']=='blind_zone' and seed in used:
            continue
        if ref['gate']=='blind_zone':
            used.add(seed)
        if ref['gate'] in ('blind_zone','blind_sweep'):
            keys=('split','seed','action','gate','cause','blocking_link','blocking_envelope','gap_mm','obb_gap_mm',
                  'min_mm','oracle_status','oracle_minimum_mm','oracle_upper_mm','oracle_contact_mm',
                  'oracle_obstacle','oracle_link','checks_600')
            cases.append({k:ref[k] for k in keys}|dict(fusion=arms.get('fusion',{}).get('gate'),
                interval=arms.get('interval',{}).get('gate'),any_shadow_clear=int(any(
                    b['gate']=='clear' for b in data if b['seed']==seed and b['mode']=='interval'))))
    for part in sorted({x['split'] for x in scenes}):
        parent=[x for x in scenes if x['split']==part]
        sample=[x for x in data if x['split']==part]
        issued=[x for x in sample if x['issued']=='1']
        gates=[x for x in cases if x['split']==part and x['gate']=='blind_zone']
        summary.append(dict(split=part,n=len(parent),initial_blind=len(gates),
            **Counter(x['oracle_status'] for x in gates),shadow_open=sum(x['any_shadow_clear'] for x in gates),
            issued=len(issued),confirmed=sum(x['success']=='1' for x in issued),
            wrong=sum(x['wrong']=='1' for x in issued),
            scene_s=statistics.mean(float(x['wall']) for x in parent),
            bytes_per_scene=statistics.mean(int(x['size']) for x in parent),
            arrays_bytes=statistics.mean(int(x['memory']) for x in parent),
            map_processing_ms=statistics.mean(float(x['map_ms']) for x in parent)))
        for key in ('original','fusion','interval'):
            z=[x for x in sample if x['mode']==key]
            if not z:
                continue
            old=[group[x['seed'],x['action']]['original'] for x in z]
            def open_path(r):
                return r['gate']=='clear' and r['eligible']=='1'
            low=[float(x['least_mm']) for x in z if x['least_mm']]
            matrix.append(dict(split=part,mode=key,n=len(z),**Counter(x['gate'] for x in z),
                dry_pass=sum(map(open_path,z)),
                new=sum(open_path(b) and not open_path(a) for a,b in zip(old,z)),
                lost=sum(not open_path(b) and open_path(a) for a,b in zip(old,z)),
                recovered_risky_start=sum(open_path(b) and a['gate']=='blind_zone'
                    and a['oracle_status']!='above_margin' for a,b in zip(old,z)),
                smallest_support_surplus_mm=min(low,default=None),
                avg_preview_ms=statistics.mean(float(x['preview_ms']) for x in z if x['preview_ms'])))
        for method in sorted({x['method'] for x in maps}):
            selected=[x for x in maps if x['method']==method and x['split']==part]
            scores.append(dict(split=part,method=method,n=len(selected),**{
                k:statistics.mean(float(x[k]) for x in selected)
                for k in ('iou','recall','false_free','unknown','over','under')}))
    for table,record in zip(('scenes','gate','cases','occupancy'),(summary,matrix,cases,scores)):
        write(SUMMARY/(name+'_'+table+'.csv'),record)
    save(SUMMARY/(name+'.json'),dict(scenes=summary,shadow=matrix,occupancy=scores,
         unit='scene for initial stop, path for sweep, command-free shadow preview',
         elapsed=load(root/'runtime.json')['wall'],input=digest(root/'run.json')))
    return summary,matrix,cases


def plot(name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    summary,matrix,cases=diagnose(name)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    chosen=sorted((x for x in cases if x['split']=='posthoc'),key=lambda x:float(x['oracle_minimum_mm']))
    x=np.arange(len(chosen))
    actual=[float(r['oracle_contact_mm'] or r['oracle_minimum_mm']) for r in chosen]
    axes[0].axhline(8,color='#a83840',lw=1.3,ls='--',label='Required 8 mm')
    axes[0].scatter(x,actual,label='Contact / convex lower bound',color='#187867')
    axes[0].scatter(x,[float(r['gap_mm']) for r in chosen],label='Original envelope',color='#b87322',marker='x')
    axes[0].set(ylabel='Initial gap (mm)',xlabel='Scene ordered by clearance',
                title='Prior blind_zone · 19 scenes',xticks=[0,4,9,14,18],xticklabels=[1,5,10,15,19])
    axes[0].legend(fontsize=8)
    for i,k in enumerate(('original','fusion','interval')):
        r=next(z for z in matrix if z['split']=='archive' and z['mode']==k)
        left=0
        for label,color in zip(('blind_zone','blind_sweep','clear'),('#aa4656','#d99032','#217966')):
            value=r.get(label,0)
            axes[1].barh(i,value,left=left,color=color,height=.57,label=label if i==0 else None)
            if value>=25:
                axes[1].text(left+value/2,i,str(value),ha='center',va='center',color='white')
            left+=value
    axes[1].set(yticks=[0,1,2],yticklabels=['Original','Multi-view','Interval'],ylim=(-.6,3),
                title='Archived actions · preview only',xlabel='Paths (4 per scene)')
    axes[1].legend(loc='upper center',ncol=3,fontsize=8)
    for a in axes:
        a.spines[['top','right']].set_visible(False)
    FIG.mkdir(exist_ok=True,parents=True)
    fig.savefig(FIG/'initial.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    if sys.argv[1]=='zo-probe':
        plot(sys.argv[1])
    else:
        diagnose(sys.argv[1])
