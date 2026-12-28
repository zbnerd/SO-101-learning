"""Cross-check pixel attribution, observation decisions and paired task outcomes."""
from collections import defaultdict
import json
from phase109_shadeset import OUT,PREV,FILES,verify,read,write
from phase109_shadealloc import EYE,OLD,plans
from phase109_pairscore import fields,floor_checks,INCIDENTS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from so101_shoulder_check import check,xy


def causes():
    def key(r):
        return tuple(r[k] for k in ('seed','camera','frame','tick'))
    frames=read(EYE/'eyeprobe/frames.csv')
    original={key(x):x for x in frames}
    assert len(frames)==len(original)
    byseed=defaultdict(list)
    for p in read(OUT/'shadeprobe/pixels.csv'):
        f=original.pop(key(p))
        assert (p['projected'],p['seen'])==(f['potential'],f['visible'])
        assert int(f['b_high5'] or 0)==int(p['high'])
        assert int(p['projected'])-int(p['seen'])==int(p['hidden'])==int(p['depth_verified'])
        for tag in ('hidden','high'):
            assert sum(int(p.get(tag+'_'+str(i)) or 0) for i in range(5,9))==int(p[tag])
        byseed[p['seed']].append(p)
    assert not original and len(byseed)==72
    for f in read(EYE/'failures.csv'):
        rows=byseed[f['seed']]
        full=sum(r['hidden']=='0' for r in rows)
        assert int(f['total'])==len(rows) and full==int(f['full_frames'])
        group='never_full' if not full else 'always_full' if full==len(rows) else 'intermittent'
        counts={key:sum(int(p[key] or 0) for p in rows) for key in ('projected','seen','hidden','high')}
        for tag in ('hidden','high'):
            for i,name in enumerate(('wrist','gripper','mount','jaw'),5):
                counts[tag+'_'+name]=sum(int(p.get(tag+'_'+str(i)) or 0) for p in rows)
        yield dict(seed=f['seed'],visibility=group,**counts,**{k:v for k,v in f.items() if k!='seed'})


def records(folder):
    byseed={r['seed']:r for r in read(folder/'audit.csv')}
    events,stages=defaultdict(list),defaultdict(list)
    for e in read(folder/'sensing.csv'):
        events[e['original']].append(e)
    for e in read(folder/'stages.csv'):
        stages[e['original']].append(e['state'])
    receipts={r['original']:r for r in read(folder/'receipts.csv')}
    for r in read(folder/'trials.csv'):
        seed=r['seed']
        a=byseed.pop(seed)
        note=receipts.pop(r['original'])
        assert r['mode']=='all-stock-normal' and a['samples']==r['steps']==note['samples']
        assert note['exact']==note['comparisons'] and len(note['payload'])==64
        assert r['states'].split('|')==stages[r['original']]
        e=events[r['original']]
        info=fields(r)
        info.update(floor_checks(r,e))
        for x in e:
            if x['kind']=='first' and x.get('required_mm'):
                expected=max(105,float(x['measured_r_mm']))+13+float(x['sigma_mm'])
                assert abs(float(x['required_mm'])-expected)<1e-6
        info.update(source=folder.name,contacts=int(a['robot_bin_contacts']),wall_mm=float(a['box_wall_lower_mm']))
        yield seed,(r,info,[v for v in e if v['kind'].startswith('shade_')])
    assert not byseed and not receipts


def gate(job):
    rows=read(OUT/job/'boundary.csv')
    assert len(rows)==len({(x['seed'],x['case']) for x in rows})==53
    accepted={x['seed'] for x in rows if x['case']=='present' and int(x['confirm'])}
    for x in rows:
        if x['case']!='present':
            assert x['steps']==x['plan']==x['confirm']=='0'
        elif int(x['confirm']):
            assert int(x['plan']) and float(x['err_mm'])<=4 and not x['latched']
    return accepted


def pairs():
    groups=json.loads((OUT/'groups.json').read_bytes())
    past={r['seed']:r for r in read(PREV/'paired.csv')}
    old={s:d for k in {r['candidate_source'] for r in past.values()}
         for s,d in records(PREV/k) if k==past[s]['candidate_source']}
    seen={x['seed']:x['visibility'] for x in causes()}
    draws={r['seed']:r for r in read(OUT/'draws.csv') if int(r['accepted'])}
    assert len(draws)==30
    fresh=dict(records(OUT/'shadebase'))
    for job,items in plans(groups):
        assert items==json.loads((OUT/(job+'.json')).read_bytes())['items']
        if job=='shadebase':
            continue
        cohort='repair' if job==OLD[0] else 'kept' if job in OLD else 'fresh'
        for s,(r,after,trace) in records(OUT/job):
            if cohort=='fresh':
                a,before,_=fresh.pop(s)
                assert draws[s]['initial']==r['initial'] and not int(draws[s]['contacts'])
                part='6251'
            else:
                a,before,_=old.pop(s)
                part='6211' if past[s]['part']=='test' else 'dev'
                assert before['recovered']==int(cohort=='kept')==int(past[s]['candidate_recovered'])
            for k in ('scene','initial','cube_x','cube_y','dest_x','dest_y','cube_yaw','dest_yaw','draws'):
                assert a[k]==r[k],(s,k)
            row=dict(seed=s,cohort=cohort,part=part,scene=r['scene'],initial=r['initial'],visibility=seen.get(s,''))
            row.update({k+'_mm':float(r[k])*1000 for k in ('cube_x','cube_y','dest_x','dest_y')})
            row['proxy_122']=check(xy(row,'cube'),xy(row,'dest'),122)
            if cohort!='fresh':
                assert row['proxy_122']==past[s]['proxy_122']
            start=[e for e in trace if e['kind']=='shade_start']
            confirmed=[e for e in trace if e['kind']=='shade_confirm']
            views=[e for e in trace if e['kind']=='shade_view']
            assert len(confirmed)<=len(start)<=1 and len({x['tick'] for x in trace})<=1
            assert len(views)==len({e['idx'] for e in views})<=20
            ok=sum(e['status']=='visible' for e in views)
            if confirmed:
                assert ok==2 and int(confirmed[0]['views'])==len(views)
            row.update(trigger=start[0]['status'] if start else '',attempt=int(bool(start)),views=len(views),
                       visible=ok,confirm=int(bool(confirmed)),tick=trace[0]['tick'] if trace else '',
                       scan_ms=trace[-1]['wall_ms'] if trace else '',
                       same_trajectory=int(a['sha256']==r['sha256']),base_sha=a['sha256'],new_sha=r['sha256'],
                       delta=after['recovered']-before['recovered'])
            if confirmed:
                from math import hypot
                row['error_mm']=1000*hypot(*(float(confirmed[0]['block_'+k])-float(r['cube_'+k]) for k in 'xy'))
            for tag,info in (('base',before),('new',after)):
                row.update({tag+'_'+key:v for key,v in info.items()})
            yield row
    assert not fresh


def summary(rows):
    for k,sub in [('repair',[r for r in rows if r['cohort']=='repair']),
                  *[(key,[r for r in rows if r['visibility']==key]) for key in
                    ('never_full','intermittent','always_full')],
                  ('kept',[r for r in rows if r['cohort']=='kept']),
                  ('fresh',[r for r in rows if r['cohort']=='fresh']),
                  ('fresh_passable',[r for r in rows if r['cohort']=='fresh' and r['proxy_122']=='passable'])]:
        m=dict(group=k,n=len(sub),gains=sum(r['delta']==1 for r in sub),losses=sum(r['delta']==-1 for r in sub))
        for key in ('attempt','confirm','same_trajectory'):
            m[key]=sum(r[key] for r in sub)
        for prefix in ('base','new'):
            for key in ('selected','plan','hold','transfer','verified','arrival_home','recovered',*INCIDENTS,'contacts'):
                name=prefix+'_'+key
                m[name]=sum(r[name] for r in sub)
        yield m


def progression(rows):
    jobs=('shadeguard','shadewide','shadecheck')
    boundary={j:gate(j) for j in jobs}
    trial=dict(records(OUT/'shadetrial'))
    cov={r['seed']:r for r in causes()}
    for r in rows:
        if r['cohort']!='repair':
            continue
        seed=r['seed']
        prev,info,trace=trial.pop(seed)
        assert (r['scene'],r['initial'])==(prev['scene'],prev['initial'])
        assert int(seed in boundary['shadewide'])==sum(e['kind']=='shade_confirm' for e in trace)
        assert int(seed in boundary['shadecheck'])==r['confirm']
        views=','.join(x['x']+'/'+x['y'] for x in read(OUT/'shadecheck/calls.csv')
                       if x['seed']==seed and x['case']=='present' and x['status']=='visible')
        yield dict(**cov[seed],vertical=int(seed in boundary['shadeguard']),
                   wide=int(seed in boundary['shadewide']),neighbor=r['confirm'],
                   trial_stop=info['stop'],trial_done=info['recovered'],tried=r['views'],clear_views=views,
                   error_mm=r.get('error_mm',''),new_selected=r['new_selected'],new_plan=r['new_plan'],
                   new_hold=r['new_hold'],new_stop=r['new_stop'],new_done=r['new_recovered'])
    assert not trial


if __name__=='__main__':
    for name in FILES:
        verify(name)
    rows=list(pairs())
    assert len(rows)==len({r['seed'] for r in rows})==len({r['scene'] for r in rows})==90
    write(OUT/'causes.csv',list(causes()))
    write(OUT/'paired.csv',rows)
    write(OUT/'summary.csv',list(summary(rows)))
    write(OUT/'progression.csv',list(progression(rows)))
