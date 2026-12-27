"""A separate stress set from new anchors. No visibility filter."""
import json
import numpy as np
from unittest.mock import patch
from phase09_range_layout import reject
from phase109_crossalloc import OUT,prior
from phase109_observations import old


def design():
    groups = json.loads((OUT/'fixtures.json').read_bytes())
    for item in groups['random']+groups['positive']:
        seed = item['seed']
        with patch.dict(old.START,both=seed):
            scene = old.layout('both',seed)
        for mm in (180,220,260):
            xy = np.array([mm*.001,0.])
            reason = reject(xy,np.array(scene.dest[:2]),scene.shape)
            if not reason and np.linalg.norm(xy-scene.cube[:2])<.030:
                reason = 'near_block'
            yield dict(item,id=f'{seed}-axis-{mm}',x=float(xy[0]),y=0.,width=30,
                       background='fixed',excluded=reason)


if __name__=='__main__':
    rows = list(design())
    prior.write(OUT/'grid.csv',rows)
    items = [r for r in rows if not r['excluded']]
    print(len(items),'eligible')
    prior.save(OUT/'more.json',items)
