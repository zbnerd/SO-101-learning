"""Independent visibility labels at HOME. No classifier, state change or command."""
import json
from pathlib import Path
import sys
import numpy as np

from phase109_spanalloc import OUT,TWIN,ROOT,prior
from phase109_spanscreen import screen
from phase109_diameter import decision
from phase109_glimpsefront import outside


def cases():
    available = {x['id']:x for x in json.loads((TWIN/'pairs.json').read_bytes())}
    selected = [available[x['id']] for x in prior.read(TWIN/'ambiguous.csv') if x['exposed_decoy']=='1']
    assert len(selected)==12
    return [dict(item,id=f"{item['id']}-{mode}-{w}",parent=item['id'],width=w,background=mode)
            for item in selected for mode,w in [('open',0),('fixed',10),('fixed',20),('fixed',30),('new',30)]]


def sample(args,item):
    from phase09_gates_probe import layout,cam
    from phase09_gates_control import view
    t,r,_,_ = args
    seed = item['seed']
    scene = layout(item)
    t.configure(seed,False)
    t.place([*scene.props(cam.scene.prop),cam.scene.prop('second_block',[item['x'],item['y']],0)])
    before = t.d.qpos.copy()
    first = prior.stationary(t,r,seed)
    assert first['certified']
    packet = view.acquire(t,r,seed,0,view.SETS['TSS'])[first['selected']][0]
    front,top = outside(packet,np.array([first['x'],first['y']]))
    row = dict(id=item['id'],seed=seed,background=item['background'],width=item['width'],
               selected=first['selected'],**decision(front,top))
    with view.shift(t,view.CAMERAS[first['selected']]):
        for camera in ('top','front'):
            for name in ('block','second_block'):
                row[camera+'_'+name] = int(t.label(r,name,camera).sum())
    assert t.d.time==0 and np.array_equal(t.d.qpos,before)
    return row,packet


if __name__=='__main__':
    todo = cases()
    prior.save(OUT/'hidden.json',todo)
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    rows = []
    with prior.local_rig(z,False) as args:
        for item in todo:
            with screen(args[0],item['width'],item['background']=='fixed'):
                row,_ = sample(args,item)
                rows.append(row)
                if len(rows)<=5:
                    print(row,flush=True)
    prior.write(OUT/'blind.csv',rows)
