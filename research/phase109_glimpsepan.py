"""Only on the six known target stops: measure footprint after a supervised LOOK."""
from pathlib import Path
import sys
from phase109_glimpsealloc import ROI,OUT,ROOT,init,local_rig,read,write,fixture
from phase109_viewlook import run
from phase109_viewgrid import footprint
from phase109_firstgate import check


def measure(args):
    rows = []
    for row in read(ROI/'roinew/trials.csv'):
        if row['reason'] not in ('target_scene','target_not_observed'):
            continue
        seed = int(row['seed'])
        item = dict(fixture(seed),initial=row['initial'])
        for goal in (-.7,.7):
            data = run(args,item,goal,True)
            print(seed,goal,data[0]['gate'],data[0]['min_mm'],[x['dy'] for x in data if x.get('necessary')],flush=True)
            rows.extend(data)
    return rows


def pairs(args):
    from phase09_gates_control import view,aligned
    rows = []
    for row in read(ROI/'roinew/trials.csv'):
        if row['reason'] not in ('target_scene','target_not_observed'):
            continue
        seed = int(row['seed'])
        item = dict(fixture(seed),initial=row['initial'])
        def audit(t,r,scene,s,stage,base):
            if stage=='before':
                return
            pan = float(t.d.qpos[t.qa[0]])
            for center in (0,-60,60,-120,120,-135,135):
                for dy in (center-43,center+43):
                    with view.shift(t,dy/1000-base):
                        packet,(b,status) = view.observe(t,r,s,75)
                        assert aligned(packet,dy/1000)
                        v = footprint(packet)
                        ok = (status=='clear' and check(b,pan)['status']=='continue_checks'
                              and v['count']==2 and not v['orphan']
                              and all(not v[k] for k in ('small_high','large_high','small_edge','large_edge')))
                        rows.append(dict(center=center,y_mm=dy,pan=pan,bin=status,eligible=int(ok),**v))
                a,c = rows[-2:]
                a['pair'] = c['pair'] = min(a['eligible'],c['eligible'])
        for goal in (-1.4,1.4,-.7,.7):
            start = len(rows)
            result = run(args,item,goal,True,audit)
            if not isinstance(result,dict):
                rows.extend(result)
            else:
                for entry in rows[start:]:
                    entry.update(result)
            print(seed,goal,round(rows[-1].get('pan',0),3),
                  [x['center'] for x in rows[start::2] if x.get('pair')],flush=True)
    return rows


if __name__=='__main__':
    detailed = '--pairs' in sys.argv
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        if detailed:
            write(OUT/'pairs.csv',pairs(args))
        else:
            write(OUT/'pan.csv',measure(args))
