"""Independent CPU repeat with on-plant TCP reading. Additional tall fork is a separate stress test."""
import json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from phase109_evidence import mounts,table,save
import phase109_paths as run
from phase10_zone_roll import rig

def worker(i):
    import torch
    torch.set_num_threads(1)
    run.CASES.update(tall=(.243,.016,.140))
    run.CASES.update(tall2=(.243,.016,.205))
    centers=json.loads(Path('centers.json').read_bytes())
    trace=[]
    def record(branch,pl,u,props):
        result=run.finish_original(branch,pl,u,props)
        tcp=[[p['x'],p['y'],p['z']] for p in branch.tape.frames if p['fsm']=='TRANSPORT']
        obs=[p for p in branch.tape.audit.rows]
        result['seated_last60']=int(len(obs)>=60 and all(p['seated'] for p in obs[-60:]))
        result['tcp_measured']=tcp
        return result
    run.finish_original=run.finish
    with patch.object(run,'finish',record),rig() as args:
        a,res=run.prefix(args,5911000)
        # Distinct temporary XML per worker.
        here=Path.cwd()/str(i)
        here.mkdir(exist_ok=True)
        import os
        os.chdir(here)
        model=run.template(args[0].mj)
        for j,case in enumerate(run.CASES):
            if j%3!=i: continue
            rows,results=run.scene(a,res,model,case,5911100+j,centers)
            for row in rows:
                record0=results.get(row['name'],{}).copy()
                tcp=np.array(record0.pop('tcp_measured',[]))
                kind=''
                if len(tcp):
                    if case=='clear':
                        kind='clear'
                    else:
                        x,w,h=run.CASES[case]
                        cross=tcp[np.argmin(abs(tcp[:,1]-run.Y))]
                        dx=cross[0]-x
                        kind='left' if dx>w/2+.025 else 'right' if dx<-w/2-.025 else 'above' if cross[2]>h else 'center'
                        record0.update(cross_x=cross[0],cross_z=cross[2])
                trace.append(dict(case=case,seed=row['seed'],name=row['name'],planned_kind=row['kind'],
                    measured_kind=kind,valid=row['valid'],reason=row['reason'],seconds=row.get('seconds'),
                    length=row.get('length'),servo_mm=row.get('servo_mm'),**record0))
        return trace
if __name__=='__main__':
    import multiprocessing as mp
    mounts()
    with mp.get_context('spawn').Pool(3) as pool:
        rows=sum(pool.map(worker,range(3)),[])
    table('replica.csv',rows)
