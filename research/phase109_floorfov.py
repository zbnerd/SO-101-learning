"""Geometric reach of oblique rays only. Use the original retry fit, never the true scene."""
import numpy as np
from phase109_floor import GRID,ANGLES,pose
from phase109_flooralloc import OUT,read,write


def oblique(side):
    for k,a in enumerate(np.arange(4)*np.pi/2+.38):
        right = np.array([-np.sin(a),np.cos(a),0.])
        v = np.array([.43*np.cos(a),.43*np.sin(a),.50])
        z = v/np.linalg.norm(v)
        yield 'legacy'+str(k+1),v+[.11,-.23,0.],np.column_stack((right,np.cross(z,right),z))
    for angle in ANGLES:
        yield str(angle),*pose(angle,side)


def support(row,mask):
    xy = np.array([row['x'],row['y']],float)
    floor,rim = float(row['floor']),float(row['rim_z'])
    target = np.c_[GRID+xy,np.full(len(GRID),floor)]
    side = 1 if float(row['center_y'])>=0 else -1
    for label,origin,R in oblique(side):
        local = (target-origin)@R
        half = -local[:,2]*np.tan(np.deg2rad(24))
        in_frame = (abs(local[:,0])<half*256/192)&(abs(local[:,1])<half)
        intercept = target+(origin-target)*((rim-floor)/(origin[2]-floor))
        inside = np.linalg.norm(intercept[:,:2]-xy,axis=1)<float(row['ox'])/2-.004
        possible = in_frame&inside
        yield dict(camera=label,x_mm=origin[0]*1000,y_mm=origin[1]*1000,z_mm=origin[2]*1000,
                   frame=int(in_frame.sum()),rim_clear=int(possible.sum()),
                   missed=int(mask.sum()),missed_in_frame=int(np.count_nonzero(mask&in_frame)),
                   missed_rim_clear=int(np.count_nonzero(mask&possible)))


def run():
    trials = read(OUT/'paired.csv')
    cameras = {x['seed']:x for x in read(OUT/'cameras.csv') if x['camera']=='original'}
    records = []
    for job in ('floorold','floorpair','floornew'):
        trace = read(OUT/job/'sensing.csv')
        for row in trials:
            seed = row['seed']
            if row['job']!=job or seed not in cameras:
                continue
            sample, = [x for x in trace if x['original'].split('_')[1]==seed and
                       x['kind']=='centered' and x['index']=='12']
            grid = np.fromstring(cameras[seed]['grid_um'],sep=' ')
            # Resolve a displayed 4.500 by counts only when unambiguous.
            n = int(cameras[seed]['unseen'])
            mask = grid>4500 if (grid>4500).sum()==n else grid>=4500
            assert len(grid)==289 and mask.sum()==n
            records.extend(dict(seed=seed,**x) for x in support(sample,mask))
    write(OUT/'fov.csv',records)


if __name__=='__main__':
    run()
