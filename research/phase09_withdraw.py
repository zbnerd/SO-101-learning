"""9l follow-up. CPU worker partitions, each seed initialized once per condition."""
import os
import sys
from time import sleep
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from phase09_place_task import trial,rig,h,bins
from phase09_withdraw_audit import Trace


def baseline(index):
    sleep(index*.65)
    rows,trace,views=[],[],[]
    with rig() as (t,r,p,model):
        for seed in range(2611000+10*index,2611010+10*index):
            row,tape=trial(t,r,p,model,seed,recorder=Trace)
            row.update(tape.totals())
            rows.append(row)
            if row["end"]=="scene":
                for frame in range(3):
                    obs,orphan,*_=bins.cam.servo.watch.sample(t,r,model,seed,frame)
                    for o in obs:
                        x=o.item
                        views.append(dict(seed=seed,frame=frame,orphan=orphan,
                            name=x.class_name,status=x.status,confidence=x.confidence,area=x.mask.sum()))
            if row["end"]=="sticky" or seed==2611000:
                trace.extend(dict(seed=seed,**x) for x in tape.samples)
    return rows,trace,views


def parallel(worker,names):
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","LP_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    with ProcessPoolExecutor(3,mp_context=get_context("spawn")) as pool:
        batches=list(pool.map(worker,range(3)))
    for i,name in enumerate(names):
        rows=[r for group in batches for r in group[i]]
        if rows:
            h.write(name+".csv",rows)


def compare(index):
    from phase09_withdraw_motion import Compare
    sleep(index*.65)
    cases=[2611001,2611002,2611004,2611016,2611024,*range(2701000,2701008)]
    study=Compare()
    runs=[]
    with rig() as inputs:
        for seed in cases[index::3]:
            row,tape=trial(*inputs,seed,study=study)
            runs.append(row)
    return runs,study.rows,study.samples


def run(inputs,seed,guard):
    from phase09_withdraw_fusion import fusion, height_veto
    row,tape=trial(*inputs,seed,recorder=Trace,study=guard)
    row.update(tape.totals(),policy="D" if guard else "A",stable=0)
    if row["withdraw"]:
        before=[f["load"] for f in tape.frames if f["stage"]=="transfer"]
        after=[f for f in tape.frames if f["stage"]=="settle"]
        if len(after)==60:
            forces=[max(x[k] for x in after) for k in ("left","right")]
            row.update(fusion(before[-30:],[x["load"] for x in after],
                              row["vision"],min(x["jaw"] for x in after),forces))
    top=1000*(row["vision_z"]-row["arr_floor"])+row["width_mm"]/2 if row["vision"] else float("nan")
    row.update(top_mm=top,vetted=height_veto(row["stable"],top))
    row.update(retry=int(getattr(guard,"retry",False)),
               extra_ik=int(getattr(getattr(guard,"instance",None),"extra",False)))
    return row,tape


def validate(index):
    from phase09_withdraw_policy import Integrated
    sleep(index*.65)
    rows,trace=[],[]
    cases=[2611001,2611002,2611004,2611016,2611024,2611003,2611021,2611008,2611017,2611019,2611022,*range(2701000,2701008)]
    with rig() as inputs:
        for seed in cases[index::3]:
            guard=Integrated()
            guard.compare=True
            row,tape=run(inputs,seed,guard)
            rows.append(row)
            trace.extend(dict(seed=seed,**s) for s in tape.samples)
    return rows,trace


def paired(index):
    """Full episodes, using alternating order of policies within a paired layout."""
    from phase09_withdraw_policy import Integrated
    sleep(index*.65)
    rows,trace=[],[]
    with rig() as inputs:
        for seed in range(2721000+index,2721030,3):
            for guard in ([None,Integrated()] if seed%4<2 else [Integrated(),None]):
                row,tape=run(inputs,seed,guard)
                rows.append(row)
                trace.extend(dict(seed=seed,policy=row["policy"],**x) for x in tape.samples)
    return rows,trace


def retention(index):
    from phase09_withdraw_policy import Integrated
    sleep(index*.65)
    failures={1,2,3,4,8,16,17,19,21,22,24}
    rows=[]
    with rig() as inputs:
        for n in range(index,30,3):
            if n not in failures:
                study=Integrated()
                study.compare=True
                rows.append(run(inputs,2611000+n,study)[0])
    return (rows,)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="regression":
        parallel(baseline,("regression","baseline_trace","scene"))
    elif mode=="exits":
        parallel(compare,("prefix","methods","exit_trace"))
    elif mode=="validate":
        parallel(validate,("validation","guard_trace"))
    elif mode=="test":
        parallel(paired,("test","paired_trace"))
    elif mode=="audit":
        parallel(retention,("retention",))
        from phase09_withdraw_fusion import challenge
        challenge(2731000,"challenge")
        from phase09_withdraw_media import record
        record(run,2611001)
    elif mode=="retention":
        parallel(retention,("retention",))
    elif mode=="controls":
        from phase09_withdraw_fusion import challenge
        challenge(2731000,"challenge")
    elif mode=="media":
        from phase09_withdraw_media import record
        record(run,int(sys.argv[2]))
    elif mode=="sensors":
        from phase09_withdraw_fusion import challenge
        challenge()
        if len(sys.argv)==2:
            sys.exit(0)
    if mode=="diagnose" or "diagnose" in sys.argv[2:]:
        from phase09_withdraw_diagnose import studies
        studies()
