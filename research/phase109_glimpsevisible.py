"""Render diagnostic silhouettes for the two completely hidden blocks. No classifier or grasp."""
from pathlib import Path
import sys
from unittest.mock import patch
from phase109_glimpsealloc import ROI,OUT,ROOT,read,write,init,local_rig,fixture
import phase109_viewaudit as previous


def scenes(args):
    records,images = [],[]
    trace = read(OUT/'glimpseold/sensing.csv')
    for row in read(ROI/'roinew/trials.csv'):
        if row['reason']!='target_not_observed':
            continue
        seed = row['seed']
        def event(kind):
            item, = [x for x in trace if x['original']==row['original'] and x['kind']==kind]
            return item
        goal = float(event('glimpse_turn')['angle'])
        a = event('glimpse_arrived')
        center = round(1000*float(event('glimpse_check')['pair']))
        pair = dict(seed=seed,goal_rad=goal,look_ticks=a['tick'],min_mm=a['min_mm'],
                    y1_mm=center-43,y2_mm=center+43)
        item = dict(fixture(int(seed)),initial=row['initial'])
        rows,panels = previous.observe(args,item,pair)
        for x in rows:
            x.update(goal=goal,actual=float(a['angle']),steps=a['tick'],min_mm=a['min_mm'])
        records.extend(rows)
        images.append((dict(pair,goal_rad=float(a['angle'])),panels))
    assert len(images)==2
    write(OUT/'visibility.csv',records)
    with patch.object(previous,'OUT',OUT):
        previous.plot(images)


if __name__=='__main__':
    z,_,_ = init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        scenes(args)
