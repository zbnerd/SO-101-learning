"""Reproduce the low-camera pilot separately on prior development fixtures, including unverified bins."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from phase109_crossalloc import OUT,ROOT,SPAN,prior
import phase109_crossgrid as geometry
from phase109_crossaudit import evaluate,screen,singles


def low(angle):
    a = np.deg2rad(angle)
    right = np.array([-np.sin(a),np.cos(a),0.])
    v = np.array([.57*np.cos(a),.57*np.sin(a),.65])
    z = v/np.linalg.norm(v)
    return np.array([.120,0.,0.])+v,np.column_stack((right,np.cross(z,right),z))


def pilot(args):
    seeds = [r['seed'] for r in prior.read(SPAN/'paired.csv') if r['recovered']=='1'][:14]
    selected = [item for item in singles() if item['id'] in seeds]
    assert len(selected)==14
    data = []
    with patch.object(geometry,'pose',low):
        for item in selected:
            with screen(args[0],30,True):
                info = evaluate(args,item,'single')
            data.append(info)
    prior.write(OUT/'low.csv',data)


if __name__=='__main__':
    z,_,_=prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args:
        pilot(args)
