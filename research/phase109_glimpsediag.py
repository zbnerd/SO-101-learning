"""Resolve the fourteen original stops. Only the analysis process reads exact centres."""
import numpy as np
from phase109_firstgate import gap_mm
from phase109_glimpsealloc import ROI,OUT,read,write


def interval(rows):
    """A negative witness at one shared yaw rules out every continuous path between the given endpoints."""
    a,b = np.array([[float(r[k]) for k in ('pan_start','pan_goal')] for r in rows]).T
    left,right = np.minimum(a,b).max(),np.maximum(a,b).min()
    if left>right:
        return None
    yaws = np.linspace(left,right,1001)
    def gap(row,y):
        return gap_mm([float(row['center_x']),float(row['center_y'])],y,
                      float(row['radius_mm'])+float(row['pad_mm']))
    for r in rows:
        assert r['link']=='shoulder' and r['status']=='envelope' and r['planned']=='0'
        assert abs(gap(r,float(r['pan']))-float(r['upper_mm']))<1e-6
    largest = np.max([gap(r,yaws) for r in rows],axis=0)
    i = int(np.argmin(largest))
    return dict(paths=len(rows),left=left,right=right,shared_pan=yaws[i],
                max_gap_mm=largest[i],best_witness_mm=max(float(r['upper_mm']) for r in rows))


def diagnose():
    audit = {a['seed']:a for a in read(OUT/'audit.csv')}
    trace = read(ROI/'roinew/sensing.csv')
    grid,pairs = (read(OUT/f) for f in ('grid.csv','pairs.csv'))
    rows = []
    for r in read(ROI/'roinew/trials.csv'):
        if r['stop']=='COMPLETE':
            continue
        s = r['seed']
        a = audit[s]
        def logs(kind):
            return [x for x in trace if x['original']==r['original'] and x['kind']==kind]
        reason = r['reason']
        row = dict(seed=s,stop=reason,stage=r['failure'],steps=r['steps'],
                   exact_home_upper_mm=a['home_upper_mm'])
        if reason.startswith('target_'):
            seen = [x for x in logs('object') if x['frame']=='2' and x['shift']==logs('target')[0]['shift']
                    and x['name']!='round_bin']
            assert int(a['visible_px'])+int(a['robot_px'])==int(a['full_px'])
            if seen:
                item = seen[0]
                row.update(name=item['name'],confidence=item['confidence'],strip_high=item['high_px'])
                assert int(a['visible_px'])==int(item['pixels'])
                row['cause'] = 'arm_fragment' if int(a['robot_px']) else 'low_confidence'
            else:
                assert not int(a['visible_px'])
                row['cause'] = 'arm_full'
            row.update(visible=a['visible_px'],total=a['full_px'],front=a['front_px'])
        elif reason=='blind_zone':
            original,refined = logs('preview')
            assert original['status']=='blind_zone' and refined['limiting']=='shoulder'
            row.update(cause='blind_shoulder',refined=refined['status'],min_mm=refined['min_mm'])
        elif reason=='placement_infeasible':
            gate, = logs('first')
            row.update(cause='home',observed_upper_mm=gate['home_upper_mm'])
        else:
            assert reason=='approach_tamp_unverified'
            proof = interval(logs('sweep'))
            assert proof['paths']==36 and proof['max_gap_mm']<0
            row.update(cause='carry_shoulder',**proof)
        if not reason.startswith('target_') and reason!='approach_tamp_unverified':
            assert float(a['home_upper_mm'])<0 and r['steps']=='0'
        for name,data in [('still',grid),('turned',pairs)]:
            seq = [x for x in data if x['seed']==s]
            if seq:
                row[name+'_pairs'] = len({(x.get('goal'),x['center']) for x in seq if x['pair']=='1'})
        rows.append(row)
    assert len(rows)==len(audit)==14
    return sorted(rows,key=lambda x:x['seed'])


if __name__=='__main__':
    data = diagnose()
    write(OUT/'diagnosis.csv',data)
    for r in data:
        print(r['seed'],r['cause'],r.get('max_gap_mm',''))
