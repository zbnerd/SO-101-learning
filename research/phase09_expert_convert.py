"""Read-only indexed learning views. Never pass a manifest, result or planner trace to a policy."""
from pathlib import Path
import json
import numpy as np
from phase09_expert import verify, unique_split, REWARD


def records(root,key):
    path=root/(key+".jsonl")
    if path.exists():
        with path.open() as f:
            yield from map(json.loads,f)


def catalog(paths,blocked=()):
    """Recover the set of completed episodes, including a previous read-only output."""
    result={}
    for root in paths:
        for path in Path(root).glob("*/manifest.json"):
            if path.parent.name.startswith("."):
                continue
            m=verify(path.parent)
            if m["id"]!=path.parent.name or m["id"] in result:
                raise ValueError("duplicate or renamed episode")
            result[m["id"]]=(path.parent,m)
    unique_split([m for _,m in result.values()],blocked)
    return result


def rank_sets(root):
    """D labels refer to this solver and budget. E retains alternatives grouped by parent."""
    groups={}
    for entry in records(root,"plans"):
        data=entry["data"]
        if entry["kind"]=="candidate":
            status=data["status"]
            known=status in ("feasible","rejected","chosen","executed")
            score=data.get("cost",data.get("edge",{}).get("cost"))
            item=dict(id=entry["id"],query=entry["parent"],feasible=status!="rejected" if known else None,
                      reason=data.get("reason"),cost=score,physical=data.get("success"))
            yield "D",item
            if known and status!="rejected" and score is not None:
                groups.setdefault(entry["parent"],[]).append((score,entry["id"]))
    for query,items in groups.items():
        if len(items)>1:
            yield "E",dict(query=query,rank=sorted(items))


def views(path,m,horizon=8,history=2):
    """Frame references only. Targets and returns never enter the observation object."""
    if horizon<1 or history<1:
        raise ValueError("empty window")
    if m["split"] not in ("train","validation","test") or m.get("oracle"):
        raise ValueError("not an eligible split")
    yield from rank_sets(path)
    events=list(records(path,"plans"))
    actions=[a["data"] for a in events if a["kind"]=="task"]
    goal=actions[0]["goal"] if actions else None
    summary=[e["data"] for e in records(path,"labels") if "result" in e["data"]]
    if not summary:
        return
    audit=summary[0]
    result=audit["result"]
    with np.load(path/"sensor/control.npz",allow_pickle=False) as z:
        q,u,t,fsm=z["q"],z["command"],z["time"],z["fsm"]
    n=len(u)
    if not (q.shape==(n+1,6) and u.shape==(n,6) and len(t)==len(fsm)==m["frames"]==n+1 and
            np.all(np.diff(t)>0) and np.isfinite(q).all() and np.isfinite(u).all()):
        raise ValueError("bad control time series")
    if not n:
        return
    with np.load(path/"sensor/physics.npz") as z:
        pad,control=z["pad"],z["ctrl"]
    assert len(pad)==len(control)==m["physics"]
    assert np.array_equal(control[np.minimum(np.arange(n)*20+20,len(control))-1],u)
    with np.load(path/"labels/audit.npz") as z:
        flags=z["flags"]
    recovered=any(e["kind"]=="recovery" for e in events)
    complete=bool(int(result["complete"]))
    if complete and result["stop"]!="COMPLETE":
        raise ValueError("inconsistent success")
    def obs(i):
        return dict(control="sensor/control.npz",rgb="sensor/rgb.npz",frame=i,
                    history=[max(0,i-history+1),i+1],goal=goal,stage=str(fsm[i]))
    for i in range(n):
        start,stop=i*20,min(len(control),(i+1)*20)
        last=i==n-1
        cut=bool(audit.get("collector_truncated",False))
        force=pad[start:stop]
        raw=dict.fromkeys(REWARD)
        raw.update(duration=float(t[i+1]-t[i]),bilateral=bool((force.min(1)>=.15).any()),
                   force_excess=max(0.,float(force.max())-12.),complete=complete if last else False)
        if last:
            raw.update(collision=bool(int(result.get("collision") or 0)),slip=result.get("slip_mm"),
                       placed_mm=result.get("placement_mm"))
        tr=dict(observation=obs(i),action_index=i,physics=[start,stop],next_observation=obs(i+1),
                terminated=last and not cut,truncated=last and cut,components=raw,
                outcome=complete if last else None,flags=flags[i].tolist() if i<len(flags) else None)
        yield "G",tr
        if goal:
            yield "H",dict(observation=obs(i),action_index=i,outcome=complete if last else None)
        if not complete or cut:
            continue
        if recovered:
            if fsm[i]=="RECOVERY" and (i==0 or fsm[i-1]!=fsm[i]):
                yield "F",dict(observation=obs(i),before=max(0,i-1),accepted=[i,n])
            continue
        if (i==0 or fsm[i-1]!=fsm[i]) and goal:
            yield "A",dict(prior=obs(i-1) if i else None,goal=goal,next_subtask=str(fsm[i]),target="block")
        if i+horizon<=n:
            sample=dict(observation=obs(i),actions=[i,i+horizon],reference="absolute_rad",
                        remaining_s=float(t[-1]-t[i]),strict=bool(int(result["strict_complete"])))
            yield "B",sample
            if i>=history-1:
                yield "C",sample


def parquet(path,output,episode,index):
    """LeRobot-style numeric subset. Images stay in the private archive."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    with np.load(path/"sensor/control.npz") as z:
        n=len(z["command"])
        fields={"observation.state":pa.array(z["q"][:-1].tolist(),type=pa.list_(pa.float64(),6)),
                "action":pa.array(z["command"].tolist(),type=pa.list_(pa.float64(),6)),
                "timestamp":z["time"][:-1],"frame_index":np.arange(n),"episode_index":np.full(n,episode),
                "index":np.arange(n)+index,"task_index":np.zeros(n,dtype=np.int64)}
    table=pa.table(fields)
    with output.open("xb") as f:
        pq.write_table(table,f,compression="zstd")
    assert pq.read_table(output).equals(table)
    return n
