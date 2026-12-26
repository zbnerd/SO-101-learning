"""7 refusals: offline IK sensitivity analysis only. Never issue these plans."""
import json,csv
from pathlib import Path
import numpy as np
from phase109_collect import ROOT,OUT,PREV,init,local_rig
from phase109_audit import read
from phase109_paths import metric,arm,bins,MultiStart,fb,wire

def reconstruct(p,choice,poses,view):
    # Last held TCP of closure and ascent are present every 5 frames.
    yaw=float(choice['axis'])
    width=.028
    jaw=arm.angle_for(p,width-.0016)
    def state(step):
        xyz=poses[step]
        start=np.r_[-np.arctan2(xyz[1],xyz[0]),-.15,.35,1.35,float(choice['roll']),jaw]
        q=arm.solve(p,start,xyz,yaw,jaw,0.)
        if q is None: raise ValueError('prefix_ik')
        return fb.Robot(q,np.zeros(6),q.copy(),np.zeros(6),xyz)
    closed,lifted=state(130),state(255)
    xy=poses[85][:2]-.0014*arm.geo.direction(yaw)
    target=arm.Target(xy,yaw,width,width)
    b=bins.Bin('round_bin',np.array([float(view[k]) for k in ('x','y')]),
        np.full(2,.208),np.full(2,.20),0.,.048,.004,1.,.004,'clear',1.,0)
    return MultiStart(p,lifted,closed,target,b,[])

def shadow(pl,offset):
    pl.goal_xy=pl.bin.center-(pl.boxes(pl.state.q)[1][-1]-pl.tcp)[:2]+[offset,0]
    info,u,_=pl.generate('B',0)
    result=dict(proxy_reason=info['status'])
    if u is None: return result,None
    # Same variable interpolation density as Planner.generate, plus t=0.
    path=[pl.state.q]
    ticks=[0.]
    for i,cmd in enumerate(u):
        last=path[-1]
        n=max(1,int(np.ceil(np.max(abs(cmd-last))/.008)))
        for j in range(1,n+1):
            path.append(last+(cmd-last)*(j/n))
            ticks.append((i+j/n)/30)
    measured=[metric(pl,q) for q in path]
    values=np.array([x[0] for x in measured])*1000
    idx=values.argmin()
    why='endpoint' if min(values[0],values[-1])<=0 else 'interior' if min(values)<=0 else 'positive'
    result.update(proxy_start_mm=values[0],proxy_goal_mm=values[-1],proxy_min_mm=min(values),
                  proxy_min_s=ticks[idx],proxy_link=measured[idx][1],proxy_obstacle=measured[idx][2],
                  proxy_location=why,proxy_frames=len(u))
    assert abs(min(values[1:])-info['clear_mm'])<1e-5
    return result,u

def main():
    z,_,_=init(ROOT/'results/local/shadow109',ROOT/'.venv/so101-assets')
    src=PREV/'zo-proof'
    tracks=json.loads((OUT/'old/audit.json').read_text())['transport']['tracks']
    get=lambda name:[r for r in read(src/(name+'.csv')) if r['track'] in tracks]
    choices=get('choices')
    events=get('events')
    poses=get('poses')
    results=[]
    paths={}
    with local_rig(z,False) as (_,_,p,_):
        for track in tracks:
            v=[x for x in get('views') if x['track']==track and x['x']][-1]
            rec=next(x for x in get('receipts') if x['track']==track)
            event=next(x for x in events if x['track']==track and x['state']=='PLAN_APPROACH')
            cache={}
            for c in (x for x in choices if x['track']==track):
                assert c['T1']==c['lift']=='1' and c['T2']=='0' and c['reason']=='carry_envelope'
                pts={int(x['step']):np.array([float(x[k]) for k in 'xyz']) for x in poses
                     if x['track']==track and x['rank']==c['rank']}
                key=tuple(np.round(np.r_[pts[85],pts[130],pts[255],float(c['axis']),float(c['roll'])],4))
                if key not in cache:
                    try:
                        pl=reconstruct(p,c,pts,v)
                        cache[key]=[shadow(pl,d) for d in (0.,-.008,.008)]
                    except ValueError as err:
                        cache[key]=[({'proxy_reason':str(err)},None)]*3
                for d,(result,u) in zip((0,-8,8),cache[key]):
                    name=track+'_'+c['rank']+'_'+str(d)
                    if u is not None: paths[name]=u
                    results.append(dict(track=track,rank=c['rank'],motion=c['motion'],offset_mm=d,
                        original_final=c['reason'],sim_s=event['sim_s'],issued=0,source=rec['path'],
                        payload_sha=rec['payload'],exact='unknown_missing_block',proxy_key=name,**result))
            print(track,len(cache),len(results),flush=True)
    assert len(results)==234
    with (OUT/'carry_offsets.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in results for k in row)))
        w.writeheader()
        w.writerows(results)
    np.savez_compressed(OUT/'carry_proxy.npz',**paths)

if __name__=='__main__': main()
