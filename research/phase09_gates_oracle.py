"""9s-i diagnostic ceiling only. Reads previously recorded packets. No simulator or dispatch."""
import inspect
import csv
import json
from pathlib import Path
import numpy as np
from phase09_gates_probe import bins, h, fixtures
ins=bins.cam.policy.ins


def gates(packet, mask):
    """Record first stopping predicate for each connected component before short circuits."""
    logs=[]
    def component(region):
        logs.append(dict(n=int(region.sum()), bin_px=int((region&mask).sum()),rim=0))
    src=inspect.getsource(bins.destination)
    src=src.replace('        pts = xyz[region]','        component(region)\n        pts = xyz[region]')
    src=src.replace('        if len(rim)<60:', '        logs[-1].update(rim=len(rim))\n        if len(rim)<60:')
    src=src.replace('        if not (.17', '        logs[-1].update(width=min(outer),length=max(outer),name=name)\n        if not (.17')
    src=src.replace('        candidates.append(Bin(','''        logs[-1].update(coverage=coverage,floor=fraction,seen=seen,high=int(occluder),
                          raised=int(raised.sum()),inner=int(inner.min()/2>=radius),status=status)
        candidates.append(Bin(''')
    ns=dict(vars(bins),component=component,logs=logs)
    exec(src,ns)
    _,status=ns["destination"](packet)
    assert status==bins.destination(packet)[1]
    obj=max(logs,key=lambda x:x['bin_px'],default=dict(n=0,bin_px=0,rim=0))
    why=[]
    if not obj['bin_px']:
        why.append('invisible')
    elif obj['n']<650:
        why.append('component')
    elif obj['rim']<60:
        why.append('rim')
    elif 'coverage' not in obj:
        why.append('size')
    else:
        for key,bad in [('sectors',obj['coverage']<.96),('occluder',obj['high']),('occupied',obj['raised']>=2),
                        ('floor',obj['floor']<.96),('density',obj['seen']<.8),('inner',not obj['inner'])]:
            if bad:
                why.append(key)
    return dict(**obj,why='|'.join(why),decision=status)


def main():
    paths={p.name:p for p in h.INPUT.rglob("*_0.npz") if p.parent.name=="sensors"}
    audit={x['seed']:x for x in csv.DictReader(Path('audit.csv').open())}
    rows,arms=[],[]
    for s in fixtures():
        k=s['seed']
        rec=audit[k]
        with np.load(paths[k+'_0.npz']) as d:
            cal=d['top_camera']
            camera=ins.Camera(cal[:3],cal[3:12].reshape(3,3),cal[-1],d['top0'].shape)
            for f in range(2):
                packet={'top':(d['top'+str(f)],camera)},{'top':d['top_reference']}
                diag=gates(packet,d[s['shape']])
                rows.append(dict(seed=k,frame=f,**diag))
                if f==0:
                    assert diag['decision']==rec['first_bin']
                if diag['decision']=='clear':
                    break
            assert diag['decision']==rec['bin']
            visible={name:int(d[name+'_clear'].sum()) for name in ('block',s['shape'])}
        # Two serial decisions. A recorded. B oracle object selection. C oracle destination
        # fit only (retains two-object scene guard). D both. No counterfactual reviews invented.
        second=bool(int(rec['allow'])) or not (set(rec['reject'].split('|'))-{'','destination'})
        bin_ok=rec['bin']=='clear'
        for label in 'ABCD':
            obj=second if label in 'AC' else True
            dest=bin_ok if label in 'AB' else True
            allow=int(rec['allow']) if label=='A' else int(dest and obj)
            arms.append(dict(seed=k,mode=label,group=s['group'],allowed=allow,bin_ok=int(dest),
                             block_clear_px=visible['block'],dest_clear_px=visible[s['shape']],physical=0))
    h.write("conditions.csv",rows)
    h.write("oracle.csv",arms)
    (h.OUT/'runtime.json').write_text(json.dumps(dict(dispatch=False,frames=len(rows),source="pixels v1")))


if __name__=='__main__':
    main()
