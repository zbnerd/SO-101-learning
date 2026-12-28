"""Post-run bearing proxy supplied for the paired development scenes. Units mm and rad."""
import csv
from collections import Counter
from pathlib import Path
import numpy as np

PIVOT=np.array([38.8353,0.])
GROUPS=('HOME_blocked','path_blocked','passable')


def margin(bin_xy,pan,need):
    u,v=np.asarray(bin_xy)-PIVOT
    x=np.cos(pan)*u-np.sin(pan)*v
    y=np.sin(pan)*u+np.cos(pan)*v
    return np.hypot(x-np.clip(x,0,50),y-np.clip(y,-20,20))-need


def azimuth_pan(p):
    return -np.arctan2(p[1]-PIVOT[1],p[0]-PIVOT[0])


def check(cube,dest,need=131.):
    if margin(dest,np.linspace(-.01,.01,21),need).max()<0:
        return GROUPS[0]
    a,b=azimuth_pan(cube),azimuth_pan(dest)
    pans=np.linspace(min(0,a,b),max(0,a,b),2001)
    return GROUPS[1] if margin(dest,pans,need).min()<0 else GROUPS[2]


def xy(row,k):
    return np.array([float(row[k+'_x_mm']),float(row[k+'_y_mm'])])


if __name__=='__main__':
    path=Path(__file__).parent/'results/phase10-paired-v1/paired.csv'
    with path.open() as f:
        rows=list(csv.DictReader(f))
    for need in (131.,117.,104.5):
        cls=[check(xy(r,'cube'),xy(r,'dest'),need) for r in rows]
        print(need,dict(Counter(cls)))
        if need==131.:
            for name in GROUPS:
                x=[r for r,c in zip(rows,cls) if c==name]
                print(name,len(x),*[sum(int(r[p+'_strict_complete']) for r in x) for p in ('current','oracle')])
