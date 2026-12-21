"""Post-freeze diagnostics. Read-only pairing of observation requests with subsequent T5 choices."""
from collections import Counter,defaultdict

from phase09_pitch_ystats import OUT, FIG, read, write, load, save
from phase09_pitch_plots import plt, TEAL, BLUE, ORANGE, GRAY, save as plot


def retry(req, plans):
    start=next((i for i,x in enumerate(req) if x["phase"]=="route" and x["result"]=="request"),None)
    if start is None:
        return None
    if sum(x["phase"]=="route" and x["result"]=="request" for x in req)!=1:
        raise ValueError("More than one route request")
    marks=req[start+1:]
    state=next((x for x in marks if x["phase"]=="confirmation"),{})
    again=next((x for x in marks if x["phase"]=="route"),None)
    pos=int(again["offset"]) if again else len(plans)
    if again and (state.get("result")!="confirmed" or not 0<pos<len(plans)):
        raise ValueError("A retry needs a confirmed observation and both sets of candidates")
    return dict(confirmed=state.get("result")=="confirmed",response=state.get("result","not_recorded"),
                initial=pos,retried=len(plans)-pos,outcome=again["result"] if again else "held",
                selected=sum(int(r["selected"]) for r in plans[pos:]))


def ties(requests):
    scores=[(float(r["score"]),float(r["angle"])) for r in requests
            if r["phase"]=="arm_view" and r["result"]=="clear" and r["score"]]
    if not scores:
        return []
    best=max(x[0] for x in scores)
    return [angle for score,angle in scores if score==best]


def analysis(rows, choices, requests, looks):
    routes=[]
    records=[]
    fates=[]
    by_seed=defaultdict(dict)
    for r in rows:
        by_seed[r["seed"]][r["policy"]]=r
        t=r["track"]
        plans=choices[t]
        result=retry(requests[t],plans)
        if result:
            routes.append(dict(track=t,seed=r["seed"],policy=r["policy"],**result,complete=r["complete"]))
            for i,plan in enumerate(plans):
                fates.append(dict(track=t,rank=plan["rank"],pass_number=1+int(i>=result["initial"]),
                        reason=plan["reason"],selected=plan["selected"]))
    for seed,group in by_seed.items():
        old=group["A"]
        ref=group["B"]
        for k,r in group.items():
            t=r["track"]
            rotation=next((x["angle"] for x in looks[t] if int(x["arrived"])),None)
            best=ties(requests[t])
            records.append(dict(track=t,seed=seed,policy=k,group=r["group"],angle=rotation,
                  best_views=len(best),angles="|".join(map(str,best)),checked=r["select_ok"],
                  terminal=r["stop"],failed_at=r["reason"] if r["complete"]=="0" else "",
                  reference_failure=old["reason"] if old["complete"]=="0" else "",
                  delta_confirmation_B=int(r["select_ok"])-int(ref["select_ok"]),
                  delta_complete_A=int(r["complete"])-int(old["complete"]),
                  delta_complete_B=int(r["complete"])-int(ref["complete"])))
    return routes,records,fates


def rejected_scenes(trials, observations, requests):
    """Describe recorded evidence, without imputing an unseen gate or a causal label."""
    packets=defaultdict(list)
    for item in observations:
        packets[item["track"]].append(item)
    rows=[]
    for r in trials:
        if r["reason"]!="target_scene" or int(r["complete"]):
            continue
        track=r["track"]
        obs=packets[track]
        if not obs or len({x["camera"] for x in obs})!=len(obs):
            raise ValueError(f"Missing or duplicated observations for {track}")
        checks=[x["result"] for x in requests.get(track,())
                if x["phase"]=="confirmation" and x["request"]=="target_identity"]
        rows.append(dict(track=track,policy=r["policy"],seed=r["seed"],packets=len(obs),
                         auxiliary="|".join(checks) or "not_recorded",
                         orphan_packets=sum(int(x["orphan"])>0 for x in obs),
                         overlap_packets=sum(int(x["matched"]) for x in obs),
                         block_packets=sum(x["name"]=="block" for x in obs),
                         visible_block_packets=sum(x["name"]=="block" and x["status"]=="visible" for x in obs),
                         occluded_packets=sum(x["status"]=="occluded" for x in obs),
                         uncertain_packets=sum(x["status"]=="uncertain" for x in obs)))
    return rows


def main():
    plan=load(OUT/"freeze.json")
    def readall(key):
        for job in plan["jobs"]:
            yield from read(OUT/job/(key+".csv"))
    def group(key):
        entries=defaultdict(list)
        for item in readall(key):
            entries[item["track"]].append(item)
        return entries
    trials=list(readall("trials"))
    assert len({r["track"] for r in trials})==len(trials)==120*len(plan["labels"])
    requests=group("requests")
    routes,records,fates=analysis(trials,group("choices"),requests,group("looks"))
    write(OUT/"route_response.csv",routes)
    write(OUT/"route_candidates.csv",fates)
    write(OUT/"changes.csv",records)
    audit=OUT/"y-audit"/"detections.csv"
    if audit.exists():
        write(OUT/"scene_evidence.csv",rejected_scenes(trials,read(audit),requests))
    after=Counter(x["reason"] for x in fates if x["pass_number"]==2)
    before=Counter(x["reason"] for x in fates if x["pass_number"]==1
                   and any(r["track"]==x["track"] and r["retried"] for r in routes))
    info=dict(requests=len(routes),seeds=len({x["seed"] for x in routes}),confirmed=sum(x["confirmed"] for x in routes),
              repeated=sum(x["retried"]>0 for x in routes),selected=sum(x["selected"] for x in routes),
              before=before, after=after, tied=[x["track"] for x in records if x["best_views"]>1],
              losses=[x["track"] for x in records if x["delta_confirmation_B"]<0])
    print(info)
    save(OUT/"route_response.json",info)
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    values=[len(routes),info["confirmed"],info["repeated"],info["selected"]]
    bars=a.barh(["Requested","Confirmed","Replanned","Selected"],values,color=[BLUE,TEAL,TEAL,ORANGE],height=.58)
    a.bar_label(bars,padding=4)
    a.set_xlim(0,max(values)+6)
    a.invert_yaxis()
    a.set_title(f'F + G · {info["seeds"]} unique scenes')
    a.set_xlabel("Controller attempts")
    reasons=sorted(set(before)|set(after),key=lambda x:(-after[x],x))
    for counts,name,color,offset in ((before,"First plan",GRAY,-.18),(after,"After update",TEAL,.18)):
        bars=b.barh([i+offset for i in range(len(reasons))],[counts[x] for x in reasons],height=.32,color=color,label=name)
        b.bar_label(bars,padding=4)
    b.set_yticks(range(len(reasons)),[x.replace("_"," ") for x in reasons])
    b.set_xlim(0,max([*before.values(),*after.values(),0])+14)
    b.invert_yaxis()
    b.set_title("Candidate outcome on retried plans")
    b.set_xlabel("Candidates")
    b.legend(loc="lower right",frameon=False)
    plot(fig,FIG/"replanning")


if __name__=="__main__":
    main()
