"""10.9 transport proposals on the same measured endpoints. SI, 30 Hz, 20 substeps."""
from copy import copy,deepcopy
import json, csv
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from phase109_collect import ROOT, OUT, init,local_rig
from phase109_fixture import prefix,parts,arm,fb,bins,Stop,Audit,ScoredStream
import phase09_carry_world as world
from phase09_carry_plan import connect,gap
from phase09_withdraw_policy import MultiStart
from phase09_carry_visibility import hidden_rays
from phase09_place_task import execute,Judge
from phase09_fsm_home import return_home
from phase09_expert import wire

# Registered box readings (observed x, width, height). The physical centers are jittered separately.
CASES=dict(clear=None,inner=(.310,.106,.230),outer=(.196,.087,.069),
           fork=(.243,.016,.068),over=(.247,.150,.074),sealed=(.335,.490,.430))
Y=-.009
CAL=dict(cal1=(.241,.014,.065),cal2=(.249,.017,.063))
MODES=['direct','left','right','above','mean','rrt','rules','kmeans']
def template(mj):
    walls={k:(v[1],.024,v[2]) for k,v in (CASES|CAL).items() if v}
    with patch.object(world,'WALLS',walls),patch.object(world,'Path',lambda x:Path.cwd()/'fixture.xml'):
        return world.model_with_walls(mj)

def fork(a,template,case,seed):
    t=world.branch(a.t,template,'clear','round_bin',seed)
    if CASES[case]:
        x,w,h=CASES[case]
        t.m.body('wall_'+case).pos[:]=[x+np.random.default_rng(seed).uniform(-.0005,.0005),Y,h/2]
        t.mj.mj_forward(t.m,t.d)
    return t

def reading(case):
    if not CASES[case]: return []
    x,w,h=CASES[case]
    # Entire box (including unobserved interior) plus 1 mm registration uncertainty.
    return [(np.array([x,Y]),np.array([w/2+.001,.013]),h+.001)]

def ik(pl,xyz):
    for tilt in (pl.tilt,.26,.36,.46,.56,.7,.9):
        q=arm.solve(pl.p,pl.state.q,np.asarray(xyz),pl.yaw,pl.state.q[5],tilt)
        if q is not None: return q

def metric(pl,q):
    tcp,c,e,n=pl.boxes(q)
    raw=gap(c,e,pl.centers,pl.sizes)
    residual=raw.copy()
    residual[:-1]-=pl.pad_margin
    residual[-1]-=pl.payload_margin
    i,j=np.unravel_index(residual.argmin(),residual.shape)
    link='payload' if i==len(c)-1 else pl.p.m.body(pl.p.m.geom_bodyid[pl.robot[i]]).name
    if c[-1,2]-e[-1,2]-pl.payload_margin<residual[i,j]:
        return c[-1,2]-e[-1,2]-pl.payload_margin,'payload','table',n
    return residual[i,j],link,'wall' if j else 'bin',n

def check(pl,name,chain,goal,case):
    row=dict(name=name,valid=0,reason='ik',stops=None,kind='',n600=0)
    if chain is None or goal is None or any(v is None for v in chain): return row,None
    assert np.array_equal(chain[-1],goal)
    row['knots']=np.asarray(chain).tolist()
    row['stops']=len(chain)-1
    with patch.object(pl,'waypoints',lambda *_:(chain,name,arm.pose(pl.p,goal)[0][2])):
        info,u,points=pl.generate('B',0)
    row.update(reason=info['status'])
    if u is None: return row,None
    path=np.array(points)[:,:3]
    row.update(seconds=len(u)/30,length=info['path_m'],rates=[info[k] for k in ('v','a','jerk')],
               residual_mm=info['clear_mm'],tcp=path.tolist(),q30=u.tolist())
    if CASES[case]:
        x,w,h=CASES[case]
        samples=path[abs(path[:,1]-Y)<=.014]
        if len(samples):
            crossing=samples[np.argmin(abs(samples[:,1]-Y))]
            dx=crossing[0]-x
            row['kind']='left' if dx>w/2+.025 else 'right' if dx<-w/2-.025 else 'above' if crossing[2]>h else 'center'
            row['cross']=crossing.tolist()
    else: row['kind']='clear'
    if not info['planned']: return row,None
    # Servo preview on the independent, empty calibrated rig. The carried volume is a fixed proxy.
    mj,m,d,_,(qa,ua,lo,hi)=pl.p.empty
    d=copy(d)
    fb.scenes.reset(mj,m,d,qa,ua,arm.h.sample(0,'empty'))
    va=m.jnt_dofadr[m.actuator_trnid[ua,0]]
    s=pl.state
    d.qpos[qa],d.qvel[va],d.ctrl[ua],d.qacc_warmstart[va]=s.q,s.velocity,s.ctrl,s.warm
    mj.mj_forward(m,d)
    # Pl.boxes writes to pl.p.d only, never to this simulation or to the plant.
    low=pl.inspect(s.q)[1]
    for cmd in u:
        prev=d.ctrl[ua].copy()
        for j in range(1,21):
            d.ctrl[ua]=prev+(cmd-prev)*(j/20)
            mj.mj_step(m,d)
            q=d.qpos[qa]
            row['n600']+=1
            _,margin,n,_,_=pl.inspect(q)
            low=min(low,margin)
            if low<=0 or n or d.ncon or d.warning.number.any() or not np.all((lo<=q)&(q<=hi)):
                row.update(reason='servo_veto',servo_mm=low*1000)
                return row,None
    row['servo_mm']=low*1000
    if max(abs(d.qvel[va]))>.02 or max(abs(d.qpos[qa][:5]-goal[:5]))>.01:
        row.update(reason='servo_unsettled')
        return row,None
    row.update(valid=1,reason='pass')
    return row,u

def propose(pl,case,seed,centers=()):
    goal=ik(pl,[*pl.goal_xy,.115])
    rows=[]
    approved={}
    def add(name,build):
        start=perf_counter()
        chain=build()
        result,u=check(pl,name,chain,goal,case)
        result.update(seed=seed,case=case,ms=1000*(perf_counter()-start))
        if u is not None: approved[name]=u
        rows.append(result)
        return chain
    add('direct',lambda:[goal])
    left=add('left',lambda:[ik(pl,[.337,Y,.115]),goal])
    right=add('right',lambda:[ik(pl,[.175,Y,.115]),goal])
    add('above',lambda:[ik(pl,[.250,Y,.180]),goal])
    if 'left' in approved and 'right' in approved:
        add('mean',lambda:[(left[0]+right[0])/2,goal])
    else:
        add('mean',lambda:None)
        rows[-1]['reason']='pair_unavailable'
    def rrt():
        if goal is None: return None
        lo=pl.p.lo.copy()
        hi=pl.p.hi.copy()
        lo[5]=hi[5]=pl.state.q[5]
        return connect(pl.state.q,goal,pl.edge,np.random.default_rng(seed),lo,hi,budget=64)
    if add('rrt',rrt) is None: rows[-1]['reason']='budget_or_goal'
    for i,c in enumerate(centers):
        add('km'+str(i),lambda:[np.r_[c,pl.state.q[5]],goal])
    return rows,approved

def choose(rows,names):
    candidates=[r for r in rows if r['name'] in names and r['valid']]
    return min(candidates,key=lambda r:(r['seconds'],r['length'],r['name']))['name'] if candidates else ''

def clone(a,t,r):
    b=copy(a)
    # Deserialised branch starts its own wall watchdog. Preserve simulated clock, token and history.
    b.clock=perf_counter()
    b.t=copy(t)
    b.t.d=copy(t.d)
    b.r=r
    for key in ('s','c','rec','events','guard','plan_rows','home_trace'):
        setattr(b,key,deepcopy(getattr(a,key)))
    b.tape=ScoredStream(b.t,b)
    for key in ('steps','frames','actions','qpos','qvel','last_force','applied','load'):
        setattr(b.tape,key,deepcopy(getattr(a.tape,key)))
    b.tape.audit=copy(a.tape.audit)
    b.tape.audit.t=b.t
    b.tape.audit.rows=list(a.tape.audit.rows)
    return b

def finish(b,pl,u,parts0):
    t=b.t
    rec=b.rec
    initial=b.tape.steps
    judge=Judge(t,'round_bin')
    def transport(_):
        b.go('PLAN_TRANSPORT')
        current=fb.Robot.read(t)
        if any(not np.array_equal(getattr(current,k),getattr(pl.state,k)) for k in ('q','velocity','ctrl')):
            raise Stop('changed_start')
        xyz=arm.pose(b.p,pl.state.q+u[-1]-pl.state.ctrl)[0]
        rec.update(plan_planned=1,goal_x=xyz[0],goal_y=xyz[1],goal_z=xyz[2])
        b.guard.instance=pl
        return pl,u,'ready'
    b.transport=transport
    with patch.object(t,'mj',b.tape):
        try:
            why=execute(t,b.r,b.p,None,rec,judge,b.guard,manager=b)
            if why not in ('confirmed','uncertain_view'): raise Stop(why)
            b.confirm()
            b.go('RETURN_HOME')
            return_home(b)
            b.go('CHECK_REMAINING_TASKS')
            b.c.completed.append(b.c.task)
            b.enter('COMPLETE',b.sim,'single_job')
        except Stop as exc:
            b.halt(str(exc),b.sim)
    rec.update(correct=bins.score(parts0,b.first,'clear')['correct'],
               post_correct=bins.score(parts0,pl.bin,'clear')['correct'])
    if judge.records: judge.score(t,rec)
    clean=b.c.state=='COMPLETE' and not(rec['unexpected'] or rec['drop'] or rec['collision'])
    result=b.tape.audit.result(clean)
    return dict(issued=int(b.tape.steps>initial),arrived=rec['transfer'],placed=result['placed'],
                home=rec['home'],complete=result['complete'],strict=int(result['complete'] and rec['strict']),
                stop=b.c.reason if not clean else 'complete',stage=b.c.state if clean else b.failure,
                elapsed=b.sim,steps=b.tape.steps,peak_n=rec.get('peak_pad_n'),slip_mm=rec.get('slip_mm'))

def scene(a,res,model,case,seed,centers,live=True):
    t=fork(a,model,case,seed)
    with t.mj.Renderer(t.m,height=192,width=256) as r:
        packet,(b,why)=bins.observe(t,r,seed,410)
        if not bins.consistent(a.first,b) or hidden_rays(packet,b)!=0 or max(abs(t.d.qvel[t.va]))>.02:
            print('sensor',case,why,hidden_rays(packet,b),flush=True)
            return [],{}
        pl=MultiStart(a.p,fb.Robot.read(t),res[-1],res[-2],b,reading(case))
        rows,approved=propose(pl,case,seed,centers)
        print(case,[(x['name'],x['reason'],round(x.get('residual_mm',0),1),x['kind']) for x in rows],flush=True)
        start=pl.state.q.tolist()
        for row in rows:
            row.update(start=start,ctrl=pl.state.ctrl.tolist(),jaw=pl.state.ctrl[5],
                       observed_bin=b.center.tolist(),wall=CASES[case],held=1,sim_start=t.d.time)
        results={}
        if live:
            for name,u in approved.items():
                same=next((k for k in results if np.array_equal(approved[k],u)),None)
                if same:
                    results[name]=dict(results[same],duplicate=same)
                    continue
                branch=clone(a,t,r)
                branch.observed(bin=b)
                results[name]=finish(branch,pl,u,parts(a.seed,'round_bin'))
                print(name,{k:v for k,v in results[name].items() if k!='tcp_measured'},flush=True)
                (Path.cwd()/(case+'-progress.json')).write_bytes(wire([rows,results]))
        return rows,results

def train(a,res,model):
    # Distinct calibration geometry; no future validation path is used to form templates.
    from phase109_audit import kmeans
    with patch.dict(CASES,CAL):
        pool=[]
        traces=[]
        for j,case in enumerate(('cal1','cal2')):
            rows,_=scene(a,res,model,case,5910100+j,[],False)
            traces+=rows
            for x in rows:
                if x['valid'] and x['name'] in ('left','right','above','rrt') and len(x['knots'])>1:
                    pool.append(x['knots'][0][:5])
        assert len(pool)>=3
        centers=kmeans(np.asarray(pool),3,803)
        return dict(training=traces,templates=centers,pool=pool)

def job(index):
    out=OUT/'scenes'
    out.mkdir(exist_ok=True,parents=True)
    z,_,_=init(ROOT/f'results/local/paths109-{index}',ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        model=template(args[0].mj)
        if index<0:
            a,res=prefix(args,5910002)
            (out/'train.json').write_bytes(wire(train(a,res,model)))
        else:
            centers=json.loads((out/'train.json').read_bytes())['templates']
            a,res=prefix(args,5911000)
            for j,case in enumerate(CASES):
                if j%3!=index: continue
                f=out/(case+'.json')
                if f.exists(): raise FileExistsError(f)
                rows,results=scene(a,res,model,case,5911100+j,centers)
                f.write_bytes(wire(dict(case=case,seed=5911100+j,rows=rows,results=results)))

if __name__=='__main__':
    import sys
    job(int(sys.argv[1]))
