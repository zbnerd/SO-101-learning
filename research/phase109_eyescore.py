"""Match every passable failure to the recorded rule and post-run ground truth."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from phase109_eyeset import OUT,PREV,read,write,verify

PHASES=('OBSERVE','SELECT_TARGET','REOBSERVE')
PARTS={'dev':'개발','test':'6211'}
EYE=OUT/'eyeprobe'


def full(f):
    return int(f['potential'])>0 and f['visible']==f['potential']


def both(f):
    return (f['b_name']=='block' and f['d_name']=='round_bin'
            and f['b_status']==f['d_status']=='visible')


def point(f,gt=False):
    return np.array([float(f[('b_t' if gt else 'b_')+dim]) for dim in 'xyz'])


def distance(a,b,gt=False):
    return float(np.linalg.norm(point(a,gt)-point(b,gt)))


def ratio(f):
    return int(f['visible'])/max(1,int(f['potential']))


def gate_stats(frames,part):
    # Sensitivity analysis, not a new veto. Restrict to correctly classified blocks.
    blocks=[f for f in frames if f['b_name']=='block']
    rows=[]
    for size in (1,3,5):
        key=f'b_high{size}'
        for visible in (True,False):
            group=[f for f in blocks if full(f)==visible]
            hits=[f for f in group if int(f[key])>0]
            rows.append(dict(part=part,side=size,full=int(visible),frames=len(group),
                seeds=len({f['seed'] for f in group}),flagged=len(hits),
                flagged_seeds=len({f['seed'] for f in hits}),clear=len(group)-len(hits),
                min_positive=min((int(f[key]) for f in hits),default=''),
                max_positive=max((int(f[key]) for f in hits),default='')))
    stats=[]
    for st in ('visible','occluded','uncertain'):
        g=[f for f in blocks if f['b_status']==st]
        errors=np.array([float(f['b_err']) for f in g])
        stats.append(dict(part=part,status=st,frames=len(g),seeds=len({f['seed'] for f in g}),
                  p50_mm=np.median(errors),p95_mm=np.percentile(errors,95),
                  maximum_mm=errors.max(),above4=int((errors>4).sum())))
    return rows,stats


def detail(r,frames,log,rims,fronts,assoc):
    seed=r['seed']
    reason=r['candidate_stop']
    last=frames[-1]
    initial=frames[2]
    assert initial['frame']=='2'
    f=last
    rule=value=truth=group=''
    attempts=[]
    if reason=='view_obstacle':
        v=fronts[seed]
        assert int(v['pred_n'])>0 and v['pred_n']==v['pred_rim']
        group='전면 경고'
        rule='거부 조건은 거리 <65 mm, 상면보다 6 mm 초과인 점 ≥1'
        value=f"추정 중심 {v['pred_n']}점, 최근접 {float(v['pred_near']):.2f} mm"
        truth=f"정답 중심 {v['true_n']}점, XY 오차 {float(v['xy_error']):.2f} mm, 전부 통 벽 범위"
    elif reason=='identity_conflict':
        v=assoc[seed]
        assert float(v['dist'])>4 and max(float(v[k]) for k in ('top','front'))<=24
        assert v['confirmed']=='1' and both(f)
        group='위치 불일치'
        rule='전면 상면 중심과 재검출 블록 XY 차이 ≤4 mm'
        value=f"{float(v['dist']):.3f} mm, {float(v['dist'])-4:.3f} mm 초과"
        truth=f"정답 대비 전면 {float(v['cap_error']):.3f} mm, 재검출 {float(v['block_error']):.3f} mm"
    elif reason=='retain_unknown':
        assert int(f['orphan'])>0 and f['orphan']==f['orphan_block']
        group='미할당 픽셀'
        rule='추가 시점의 미할당 전경 = 0 px'
        value=f"{f['orphan']} px 미할당, 시점 {float(f['shift']):+.0f} mm"
        truth=f"모두 블록 픽셀, 해당 시점 {f['visible']}/{f['potential']} px 보임"
    elif reason=='glimpse_unverified':
        hidden=[x for x in log if x['kind']=='glimpse_pair']
        assert len(hidden)==7 and all(x['status']=='rim_hidden' for x in hidden)
        rr=rims[seed][-7:]
        bins=[x for x in log if x['kind']=='bin' and x['frame']=='75'][-7:]
        for b,m in zip(bins,rr,strict=True):
            assert abs(1000*float(b['shift'])-float(m['shift']))<1e-6
            if b['coverage']:
                assert float(b['coverage'])==int(m['occupied_sectors'])/32
            attempts.append(dict(seed=seed,camera=m['camera'],shift_mm=m['shift'],decision=b['status'],
                bin_min_mm=m['outer_min'],sectors=m['occupied_sectors'],bin_fit_err_mm=m['center_error']))
        group='통 확인 실패'
        if all(x['status']=='uncertain' for x in bins):
            assert max(float(x['outer_min']) for x in rr)<=170
            rule='통 외곽 짧은 지름 >170 mm'
            value=f"7회 최대 {max(float(x['outer_min']) for x in rr):.2f} mm"
            truth=f"실제 외경 약 209 mm, 탈락한 피팅 중심 오차 최소 {min(float(x['center_error']) for x in rr):.2f} mm"
        else:
            assert all(x['status']=='occluded' for x in bins)
            rule='통 테두리 32구역 중 96% 이상'
            m=max(int(x['occupied_sectors']) for x in rr)
            value=f"7회 최대 {m}/32 ({100*m/32:.1f}%)"
            truth=f"최소 31구역에 {31-m}구역 부족, 피팅 중심 오차 최소 {min(float(x['center_error']) for x in rr):.2f} mm"
    elif reason=='pair_unverified':
        votes=[v for v in log if v['kind']=='decision' and v['action']=='confirmation' and int(v['tick'])>0]
        # Only the views actually reached. A failed first view does not imply anything about the second.
        starts=[x for x in frames if x['frame']=='80' and int(x['tick'])>0]
        assert len(starts)==len(votes)==5
        good=[]
        for v,a in zip(votes,starts,strict=True):
            if v['status']=='identity_veto':
                i=frames.index(a)
                a=frames[i+2]
                assert a['frame']=='82' and both(a) and a['b_confirmed']=='1'
                assert distance(a,initial)>4
                good.append(a)
            else:
                assert v['status']=='unverified' and not both(a)
            attempts.append(dict(seed=seed,camera=a['camera'],shift_mm=a['shift'],decision=v['status'],
                    pix=a['visible'],potential=a['potential'],block=a['b_name'],conf=a['b_p'],
                    block_status=a['b_status'],dest_status=a['d_status'],high=a['b_high5'],
                    block_err_mm=a['b_err'],delta3_mm=distance(a,initial) if a['b_name']=='block' else '',
                    true_delta3_mm=distance(a,initial,True)))
        if good:
            f=min(good,key=lambda x:distance(x,initial))
            group='위치 불일치'
            rule='초기 블록과 3번째 재관측의 XYZ 차이 ≤4 mm'
            value=f"{len(good)}회 최소 {distance(f,initial):.3f} mm, 나머지 {5-len(good)}회 가림"
            truth=(f"초기 XY 오차 {float(initial['b_err']):.2f} mm, 재관측 {float(f['b_err']):.2f} mm, "
                   f"실제 XYZ 이동 {distance(f,initial,True):.2f} mm")
        else:
            f=max(starts,key=lambda x:(ratio(x),float(x['b_p'] or 0)))
            group='동시 확인 실패'
            rule='두 시점 모두 블록·통 visible, 5회 중 1쌍 필요'
            value=f"0/5쌍, 최다 노출 시 {f['b_name'] or '미검출'} p={float(f['b_p'] or 0):.3f}, 주변 {f['b_high5']} px"
            truth=f"해당 블록 {f['visible']}/{f['potential']} px, XY 오차 {float(f['b_err']):.2f} mm"
    else:
        assert reason in ('target_scene','target_not_observed')
        if not f['b_name']:
            group='노출 부족'
            if int(f['orphan']):
                rule='미할당 전경 = 0 px, 연결 영역 ≥5 px'
                value=f"미할당 {f['orphan']} px, 최대 연결 {f['component']} px"
            elif reason=='target_not_observed':
                rule='블록 검출 1개 필요'
                value=f"블록 0개, 최대 연결 {f['component']} px"
            else:
                assert f['d_status']=='occluded'
                rule='모든 검출 visible, 블록 1개 필요'
                value=f"통 주변 {f['d_high5']} px가 50 mm 초과, 블록 0개"
            truth=f"블록 {f['visible']}/{f['potential']} px, 중심 추정 없음"
        else:
            assert f['b_status']=='occluded'
            if f['b_name']=='block':
                group='동시 확인 실패'
                rule='블록 주변 50 mm 초과 픽셀 = 0'
                value=f"마지막 {f['b_high5']} px, p={float(f['b_p']):.3f}"
            else:
                group='가림과 분류'
                rule='주변 높은 픽셀 = 0, block 필요, p<0.50이면 unknown'
                value=f"{f['b_name']} p={float(f['b_p']):.4f}, 주변 {f['b_high5']} px"
            truth=f"실제 블록 {f['visible']}/{f['potential']} px, XY 오차 {float(f['b_err']):.2f} mm"
    best=max(frames,key=lambda x:(ratio(x),int(x['visible'])))
    # Retain the source frame used in the actual front/auxiliary test as well as the top detection.
    gate_camera=(fronts[seed]['camera'] if reason=='view_obstacle' else
                 (','.join(x['camera'] for x in attempts) if attempts else f['camera']))
    return dict(seed=seed,part=r['part'],phase=r['candidate_failure'],reason=reason,group=group,
                rule=rule,value=value,truth=truth,job=r['candidate_source'],camera=f['camera'],gate_camera=gate_camera,
                tick=f['tick'],shift_mm=f['shift'],best_camera=best['camera'],best_px=best['visible'],
                expected_px=best['potential'],full_frames=sum(map(full,frames)),total=len(frames),
                simultaneous=sum(map(both,frames)),pair_views=len({x['shift'] for x in frames if both(x)}),
                block_xy_error_mm=f['b_err'],bin_xy_error_mm=f['d_err']),attempts


def compute():
    verify('eyeprobe')
    pairs=read(PREV/'paired.csv')
    observed=read(EYE/'frames.csv')
    by_seed=defaultdict(list)
    rims=defaultdict(list)
    for x in read(EYE/'rim.csv'):
        rims[x['seed']].append(x)
    fronts={x['seed']:x for x in read(EYE/'front.csv')}
    assoc={x['seed']:x for x in read(EYE/'association.csv')}
    for f in observed:
        assert int(f['outside'])==0 and 0<=int(f['visible'])<=int(f['potential'])
        by_seed[f['seed']].append(f)
    selected=[r for r in pairs if r['proxy_122']=='passable']
    assert {r['seed'] for r in selected}==set(by_seed)
    groups=defaultdict(list)
    for job in {r['candidate_source'] for r in selected}:
        for x in read(PREV/job/'sensing.csv'):
            groups[x['original'].split('_')[1]].append(x)
    result={k:[] for k in ('summary','failures','attempts','errors','strips','matches')}
    for part in PARTS:
        pop=[r for r in pairs if r['part']==part]
        for key,subset in [('all',pop),('valid',[r for r in pop if int(r['initial_contacts'])==0]),
                           ('passable',[r for r in pop if r['proxy_122']=='passable'])]:
            counts=Counter()
            for r in subset:
                if r['candidate_recovered']=='1':
                    counts['completed']+=1
                elif r['candidate_failure'] in PHASES:
                    counts['observation']+=1
                elif r['candidate_failure']=='PLAN_APPROACH':
                    counts['approach']+=1
                else:
                    counts['other']+=1
            result['summary'].append(dict(part=part,group=key,n=len(subset),
                baseline=sum(int(r['baseline_recovered']) for r in subset),**counts))
        group=[x for r in selected if r['part']==part for x in by_seed[r['seed']]]
        a,b=gate_stats(group,part)
        result['strips'].extend(a)
        result['errors'].extend(b)
    for r in selected:
        seed=r['seed']
        frames=by_seed[seed]
        log=groups[seed]
        exported=[x for x in log if x['kind'] in ('evidence','frame')]
        # Extra identity checks during PLAN_APPROACH are only present in the raw camera log.
        if len(frames)>len(exported):
            assert r['candidate_failure']=='PLAN_APPROACH'
            assert all(80<=int(x['frame'])<=84 for x in frames[len(exported):])
        for x,f in zip(exported,frames[:len(exported)],strict=True):
            assert x['tick']==f['tick'] and x['frame']==f['frame'] and x['orphan']==f['orphan']
            assert abs(float(x['shift'])*1000-float(f['shift']))<1e-6
            if x.get('cube') and f['b_name']=='block':
                assert abs(float(x['cube_conf'])-float(f['b_p']))<1e-9 and x['cube']==f['b_status']
        if r['candidate_failure'] in PHASES and r['candidate_recovered']=='0':
            row,attempts=detail(r,frames,log,rims,fronts,assoc)
            result['failures'].append(row)
            result['attempts'].extend(attempts)
        views=[x for x in frames if both(x) and x['b_confirmed']=='1']
        cross=[(distance(a,b),a,b) for a,b in combinations(views,2) if abs(float(a['shift'])-float(b['shift']))>1e-6]
        if cross:
            max_mm,a,b=max(cross,key=lambda z:z[0])
            result['matches'].append(dict(part=r['part'],seed=seed,views=len(set(x['shift'] for x in views)),
                max_mm=max_mm,camera1=a['camera'],camera2=b['camera'],actual_mm=distance(a,b,True),
                max_xy_error_mm=max(float(x['b_err']) for x in views),reason=r['candidate_stop']))
    return result


if __name__=='__main__':
    results=compute()
    for k,rows in results.items():
        write(OUT/(k+'.csv'),rows)
    print(Counter(r['group'] for r in results['failures']))
