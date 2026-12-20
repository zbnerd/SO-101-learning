"""9x analysis on reduced tables. Keep multi-object plan witnesses apart from robot executions."""
from collections import defaultdict
import numpy as np
from phase09_pitch_xcpu import OUT, ROOT, development, read, load, PITCH
from phase09_pitch_cpu import save,write
from phase09_pitch_stats import summarize,exact,flag
from phase09_pitch_plots import plt,plot_rates,spatial,save as figure,BLUE,ORANGE,TEAL

FIG=ROOT/"figures/phase09/fusion"


def values(rows,col):
    return np.asarray([float(x[col]) for x in rows if x.get(col) not in (None,"")])


def average(rows,col):
    arr=values(rows,col)
    return float(arr.mean()) if arr.size else None


def percentile(rows,col):
    arr=values(rows,col)
    return float(np.percentile(arr,95)) if arr.size else None


def geometry(job):
    base=OUT/job
    metrics=read(base/"geometry.csv")
    tests=read(base/"clearance.csv")
    plans=read(base/"planning.csv")
    successes={k:{r["seed"] for r in plans if r["method"]==k and flag(r,"found")} for k in [*"ABCDEFGHIJK","Oracle"]}
    profiles=[]
    for k,passed in successes.items():
        new=len(passed-successes["A"])
        lost=len(successes["A"]-passed)
        z=[r for r in plans if r["method"]==k]
        assert len(z)==len({r["scene"] for r in z})==110
        profiles.append(dict(method=k,plans=len(passed),scenes=len(z),gain=new,loss=lost,
                         mcnemar=exact(new,lost),mean_ms=average(z,"ms"),p95_ms=percentile(z,"ms"),
                         **{f'L{j}':sum(int(r["found"]) for r in z if int(r["level"])==j) for j in range(11)}))
    write(base/"witness.csv",profiles)
    aggregates=[]
    for k in "ABCDEFGHIJK":
        m=[r for r in metrics if r["method"]==k]
        z=[r for r in tests if r["method"]==k]
        assert len({(x["seed"],x["key"]) for x in m})==len(m)
        safe=sum(float(r["actual_mm"])>=0 for r in z)
        agg=dict(method=k,matched=len(m),xy_mm=average(m,"xy_mm"),radius_bias_mm=average(m,"error_mm"),
                 worst_mm=float(min(values(m,"worst_mm"))),under=int(sum(values(m,"worst_mm")< -1e-5)),
                 smaller_nominal=int(sum(values(m,"radius_mm")<values(m,"nominal_mm"))),
                 covered=average(m,"coverage"),common_us=average(m,"common_us"),method_us=average(m,"compute_us"),
                 storage_bytes=average(m,"bytes"),tests=len(z),safe=safe,unsafe=len(z)-safe,
                 false_approve=int(sum(values(z,"false_approve"))),false_reject=int(sum(values(z,"false_reject"))),
                 clearance_mae=float(np.abs(values(z,"err_mm")).mean()))
        aggregates.append(agg)
    write(base/"boundary.csv",aggregates)
    # Diagnostic associations. No acceptance threshold is learned from these strata.
    by=[]
    for name,pred in [("self_occluded",lambda x:float(x["self_hidden"] or 0)>0),
                      ("few_points",lambda x:float(x["density"])<.5),("front_missing",lambda x:not int(x["front_points"])),
                      ("misclassified",lambda x:x["name"].removeprefix("second_")!=x["pred"]),
                      ("center_gt_2mm",lambda x:float(x["xy_mm"])>2),("rotated",lambda x:abs(float(x["angle"]))>.05)]:
        for yes in (False,True):
            segment=[x for x in metrics if x["method"]=="B" and pred(x)==yes]
            by.append(dict(stratum=name,present=int(yes),matched=len(segment),mean_mm=average(segment,"worst_mm"),
                       under=int(sum(values(segment,"worst_mm")< -1.e-5)),xy_mm=average(segment,"xy_mm")))
    write(base/"associations.csv",by)
    save(base/"geometry_summary.json",dict(phase="9x",job=job,denominator=110,execution=False,
         plans=profiles,boundary=aggregates,units="mm, 72 sampled XY supports, projected tests only"))
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5),layout="constrained",width_ratios=[1.2,1])
    a.bar(range(12),[x["plans"] for x in profiles],color=[BLUE]+[TEAL]*10+[ORANGE])
    a.set(xticks=range(12),xticklabels=[*"ABCDEFGHIJK","GT"],ylabel="Scenes with a plan  /  110",ylim=(0,110))
    a.set_title("Search witnesses · no execution")
    a.axhline(profiles[0]["plans"],color="#345378",ls=":",lw=1.1)
    for n,x in enumerate(profiles):
        a.text(n,x["plans"]+2,str(x["plans"]),ha="center",fontsize=9)
    b.barh(np.arange(11),[x["under"] for x in aggregates],color=ORANGE,label="Outside estimated support")
    b.barh(np.arange(11),[x["matched"]-x["under"] for x in aggregates],
           left=[x["under"] for x in aggregates],color=TEAL,label="Covered")
    b.set(yticks=range(11),yticklabels=list("ABCDEFGHIJK"),xlabel="Matched objects")
    b.invert_yaxis()
    b.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,-.21),ncol=2,fontsize=8)
    b.set_title("72 directions per object · XY projection")
    figure(fig,FIG/job/"geometry")
    print(job,[(x["method"],x["plans"]) for x in profiles])


def stage_metrics(root,jobs,rows,labels):
    timings=defaultdict(float)
    stages=defaultdict(list)
    for job in jobs:
        for row in read(root/job/"events.csv"):
            if row["previous"].startswith("PLAN_"):
                timings[row["track"]]+=float(row["wall_s"])
        if (root/job/"stages.csv").exists():
            for r in read(root/job/"stages.csv"):
                stages[r["track"]].append(r)
    by_arm=[]
    for k in labels:
        sample=[x for x in rows if x["policy"]==k]
        assert len(sample)==120
        track=[timings[r["track"]] for r in sample]
        checks=[e for x in sample for e in stages[x["track"]]]
        new=[x for x in sample if int(x["look_count"])>0 or int(x["reviewed"])>0]
        records=[x for x in checks if x["stage"]=="carry"]
        recovery=[x for x in checks if x["stage"]=="recheck"]
        by_arm.append(dict(policy=k,n=len(sample),plan_mean_s=np.mean(track),plan_p95_s=np.percentile(track,95),
            wall_p95_s=percentile(sample,"elapsed"),reviewed=len(new),review_select=sum(flag(x,"select_ok") for x in new),
            review_complete=sum(flag(x) for x in new),t5_evaluated=sum(flag(x,"t5")>0 for x in sample),
            t5_plan=sum(flag(x,"t5")>0 and flag(x,"plan") for x in sample),
            live_servo=sum(values(records,"checks600")),broad=sum(values(records,"broad")),
            precise=sum(values(records,"precise")),cache_hits=sum(values(records,"cache_hits")),
            extra_review=len(recovery),confirmed=sum(x["result"]=="confirmed" for x in recovery),
            square_extent=sum(x["stage"]=="extent" and x["forecast"]=="0" and x["refined"]=="1" for x in checks),
            broad_veto=sum(x["stage"]=="broad" and x["result"] in ("path","initial_interference") for x in checks),
            support_ok=sum(x["stage"]=="support600" and x["result"]=="clear" for x in checks)))
    write(root/"timing.csv",by_arm)


def main():
    for job in ("x-shapes","x-multi"):
        if (OUT/job/"planning.csv").exists():
            geometry(job)
    if (OUT/"x-dev/trials.csv").exists():
        labels=load(OUT/"development.json")["labels"]
        rows=development()
        summarize([x for x in rows if x["split"]=="validation"],labels,OUT/"x-dev")
        write(OUT/"x-dev/regression.csv",[x for x in rows if x["split"]=="regression"])
        plot_rates(OUT/"x-dev",labels,FIG/"x-dev")
    for root in (PITCH,OUT):
        if not (root/"freeze.json").exists():
            continue
        spec=load(root/"freeze.json")
        jobs=spec["jobs"]
        if not all((root/job/"trials.csv").exists() for job in jobs):
            continue
        rows=[r for job in jobs for r in read(root/job/"trials.csv")]
        labels=spec["labels"]
        assert len(rows)==120*len(labels)
        stage_metrics(root,jobs,rows,labels)
        if root==OUT:
            summarize(rows,labels,root)
            plot_rates(root,labels,FIG)
            spatial(rows,labels,FIG)


if __name__=="__main__":
    main()
