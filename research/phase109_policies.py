"""9n inference only. New dev seeds. Every dispatched substep remains under the original guard."""
from copy import copy
import torch
from phase109_evidence import mounts,table,np,sha256
import phase09_scale_roll as scale
from phase09_compare import ScoredTask,ScoredStream
from phase09_reflex_noise import forecast

SEEDS=(5918200,5918201)
KINDS=('bc','act','diffusion')
def rmse(x,y): return float(np.sqrt(np.mean(np.square(x-y))))

class Replay(ScoredStream):
    reference=None
    def mj_step(self,m,d):
        if d is self.t.d and self.reference is not None:
            if self.steps>=len(self.reference) or not np.array_equal(d.ctrl[self.t.ua],self.reference[self.steps]):
                raise scale.Stop('replay_mismatch')
            d.ctrl[self.t.ua]=self.reference[self.steps]
        super().mj_step(m,d)

def expert(args,seed,renderer):
    t=args[0]
    reference=None
    rows=[]
    for repeat in range(2):
        a=ScoredTask(*args,seed)
        a.tape=Replay(t,a)
        a.tape.reference=reference
        rec,tape=a.perform(home=True)
        u=np.array(tape.actions)
        clean=rec['end']=='COMPLETE' and not(rec['unexpected'] or rec['drop'] or rec['collision'])
        outcome=tape.audit.result(clean)
        rows.append(dict(seed=seed,repeat=repeat,commands=len(u),sha=sha256(u.tobytes()).hexdigest(),
                         end=rec['end'],reason=rec['reason'],strict=rec['strict'],**outcome))
        reference=u
    print('expert',seed,[(x['complete'],x['reason']) for x in rows],flush=True)
    if not len(u) or len(u)%20: return rows,{},np.empty((0,6))
    commands=u[19::20]
    frames=tape.frames
    samples={}
    stages=[row['fsm'] for row in frames]
    indexes={'start':0,'transition':next((i for i,x in enumerate(stages) if x!=stages[0]),None)}
    for phase,state in [('straight','DESCEND'),('pregrasp','GRASP')]:
        ix=[i for i,x in enumerate(stages) if x==state]
        if ix: indexes[phase]=ix[len(ix)//2] if phase=='straight' else max(0,ix[0]-1)
    for phase,i in indexes.items():
        if i is None: continue
        d=copy(t.d)
        d.qpos[:]=tape.qpos[i]
        t.mj.mj_forward(t.m,d)
        rgb=scale.policy.observe(t.mj,renderer,t.opts,d)
        hist=np.stack([tape.qpos[max(0,i-j)][t.qa] for j in range(9)]).astype(np.float32)
        samples[phase]=(hist,rgb,i)
    return rows,samples,commands

def test_views(scenes,models):
    rows=[]
    for j,seed in enumerate(SEEDS):
        _,samples,u=scenes[j]
        other=scenes[1-j][1]
        for phase,(q,img,i) in samples.items():
            eps=torch.randn(1,8,6,generator=torch.Generator().manual_seed(803+i))
            for kind,weights in models.items():
                predict=lambda h,x:scale.policy.predict(kind,weights,h,x,eps,0.)
                y=predict(q,img)
                views={'normal':y,'masked':predict(q,np.zeros_like(img)),
                       'stationary':predict(np.repeat(q[:1],9,0),img)}
                if phase in other: views['other']=predict(q,other[phase][1])
                for mode,v in views.items():
                    rows.append(dict(seed=seed,model=kind,phase=phase,frame=i,mode=mode,
                       arm_delta_rad=rmse(v[:5],y[:5]),jaw_delta_rad=float(v[5]-y[5]),
                       expert_arm_rad=rmse(v[:5],u[i,:5]),expert_jaw_rad=float(v[5]-u[i,5])))
    return rows

class Probe:
    def __init__(self,kind,mode):
        self.kind,self.mode=kind,mode
        self.bank={}
        self.records=[]
    def layout(self,layout): return layout
    def command(self,k,weights,history,rgb,noise):
        if self.mode=='first':
            u=scale.policy.predict(self.kind,weights,history,rgb,noise,0.)
        else:
            if self.mode=='ensemble' or k%4==0:
                # forecast adds the generation-time anchor once to all 8 items.
                self.bank[k]=forecast(weights[self.kind],history[None],rgb[None],
                                      None if self.kind=='act' else noise,8)[0]
            if self.mode=='ensemble':
                u=np.mean([seq[k-i] for i,seq in self.bank.items() if k-i<8],axis=0)
            else:
                u=self.bank[k-k%4][k%4]
        self.records.append((u.copy(),history[0].copy()))
        return u.astype(float),True

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    mounts()
    models={kind:scale.read(kind+'_100')[1] for kind in KINDS}
    trials=[]
    series=[]
    with scale.rig() as args:
        t=args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as r:
            scenes=[expert(args,seed,r) for seed in SEEDS]
            table('expert.csv',[x for a,_,_ in scenes for x in a])
            table('inputs.csv',test_views(scenes,models))
            for seed,(records,_,commands) in zip(SEEDS,scenes):
                for kind,weights in models.items():
                    for mode in (['first'] if kind=='bc' else ['first','four','ensemble']):
                        probe=Probe(kind,mode)
                        rows,trace=scale.rollout(t,r,seed,kind+'_100',kind,weights,True,scale.LIMIT,True,probe=probe)
                        trial=rows[0]
                        assert trial['initial']==records[0]['initial']
                        trial.update(schedule=mode)
                        trials.append(trial)
                        for i,(u,q) in enumerate(probe.records):
                            step=trace[i] if i<len(trace) else {}
                            ref=commands[i] if i<len(commands) else None
                            series.append(dict(seed=seed,model=kind,schedule=mode,frame=i,
                               expert_arm_rad=rmse(u[:5],ref[:5]) if ref is not None else None,
                               expert_jaw_rad=u[5]-ref[5] if ref is not None else None,
                               wrist_rad=q[4],target_wrist_rad=u[4],target_gap_rad=u[5],gap_rad=q[5],
                               distance_mm=step.get('after_distance_mm'),left_n=step.get('left_n'),
                               right_n=step.get('right_n'),issued=int(trial['steps']>20*i)))
                        print('9n',seed,kind,mode,trial['steps'],trial['stop'],flush=True)
                        table('schedules.csv',trials)
                        table('onset.csv',series)
if __name__=='__main__': main()
