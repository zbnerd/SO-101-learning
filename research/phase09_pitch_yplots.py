"""9y. Read-only analysis of HOME views. Do not infer safety of a path from a single pose."""
from collections import Counter
import numpy as np
from phase09_pitch_cpu import read, save, write
from phase09_pitch_yap import analyze
from phase09_pitch_ycpu import OUT, FIG, OLD
from phase09_pitch_plots import plt, BLUE, TEAL, ORANGE, GRAY, save as plot


def first_tests(rows, origins):
    out=[]
    for r in rows:
        if r["legacy_first"]!="1":
            continue
        seed=int(r["seed"])
        old=origins.get((r["seed"],r["scene"]),set())
        out.append({**r,"prior":"|".join(sorted(old)),"same":int(r["gate"] in old) if old else None})
    assert len({x["seed"] for x in out})==len(out)
    return out


def summarize(rows):
    def finite(key):
        return [float(x[key]) for x in rows if x.get(key,"")!=""]
    def limits(values):
        return [min(values),float(np.median(values)),max(values)] if values else []
    return dict(n=len(rows),gate=Counter(x["gate"] for x in rows),
                link=Counter(x["blocking_link"] for x in rows),cause=Counter(x["cause"] for x in rows),
                reference=Counter("unresolved_zero" if x.get("actual_mm") and float(x["actual_mm"])==0
                                  else x["reference"] for x in rows),
                estimate_mm=limits(finite("gap_mm")),actual_mm=limits(finite("actual_mm")),
                checks=limits(finite("checks_600")),elapsed_ms=limits(finite("preview_ms")),
                obb_over_8=sum(v>8 for v in finite("obb_gap_mm")),
                no_allowance_over_8=sum(v>8 for v in finite("shadow_without_4mm")),
                teacher_aabb_over_8=sum(v>8 for v in finite("teacher_bin_aabb_mm")),
                teacher_obb_over_8=sum(v>8 for v in finite("teacher_bin_obb_mm")))


def blind_table(base, directory):
    rows = read(base/"blind.csv")
    origins={}
    for path in sorted(OLD.glob("final-*/trials.csv")):
        for x in read(path):
            if x["reason"] in {"blind_zone","blind_sweep"}:
                origins.setdefault((x["seed"],x["scene"]),set()).add(x["reason"])
    assert len(origins)==45
    first=first_tests(rows,origins)
    write(base/"first.csv",first)
    comparable=[x for x in first if x["prior"]]
    classes=("blind_zone","blind_sweep")
    info=dict(scenes=len({x["scene"] for x in rows}), repeats=len(origins), matched=sum(x["same"] for x in comparable),
              no_turn=len(origins)-len(comparable), all_first=summarize(first),
              within_repeats={k:summarize([x for x in comparable if x["gate"]==k]) for k in classes})
    # Raw MuJoCo zero at non-contact is ambiguous. Preserve source and amend derived labels.
    result=[]
    for key in sorted({x["candidate"] for x in rows}):
        group=[r for r in rows if r["candidate"]==key]
        score=np.array([float(r["gain"]) for r in group])
        result.append(dict(candidate=key,kind=group[0]["kind"],n=len(group),
                   eligible=sum(int(x["eligible"]) for x in group),
                   proposed=sum(int(x["proposed"]) for x in group),
                   gain=float(np.mean(score)),positive=int(sum(score>0)),
                   initial=sum(r["gate"]=="blind_zone" for r in group),
                   sweep=sum(r["gate"]=="blind_sweep" for r in group)))
    write(base/"view_summary.csv",result)
    save(base/"blind_summary.json",info)
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    for k,c in zip(classes,[BLUE,ORANGE]):
        selected=[r for r in comparable if r["gate"]==k]
        a.scatter([float(r["gap_mm"]) for r in selected],[float(r["actual_mm"]) for r in selected],
                  c=c,s=37,alpha=.76,label=f"{k} ({len(selected)})")
    a.axhline(8,color=GRAY,ls="--")
    a.axvline(8,color=GRAY,ls="--")
    a.set(title="First planned look  /  historical vetoes",xlabel="Estimated gap at veto (mm)",
          ylabel="Minimum physical geometry gap at same pose (mm)")
    a.legend(frameon=False)
    order=sorted(result,key=lambda x:x["gain"])
    b.barh([x["candidate"] for x in order],[x["gain"] for x in order],
           color=[TEAL if x["kind"]=="virtual" else BLUE for x in order])
    b.set(title="Potential visibility gain  /  all HOME scenes",xlabel="Additional coverage of cube and bin regions (sum)")
    plot(fig,directory/"clearance")
    return info


def detection(base,directory):
    all_data=analyze(base)
    save(base/"detector_summary.json",all_data)
    historical=all_data["subgroups"]["historical"]
    for name in ("tracking","detect","oracle"):
        write(base/(name+"_historical.csv"),[dict(method=k,**{i:v for i,v in r.items() if i!="class_scores"})
              for k,r in sorted(historical[name].items())])
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    entries=[(k,r) for k,r in sorted(historical["detect"].items()) if r["available"]]
    x=np.arange(len(entries))
    for offset,field,name,color in [(-.2,"f1","F1",TEAL),(.2,"map50_95","mAP 50–95",BLUE)]:
        a.bar(x+offset,[v[field] for k,v in entries],.39,label=name,color=color)
    a.set_xticks(x,[k for k,v in entries])
    a.set(title="Detection  /  historical 120",ylim=(0,1.11))
    a.legend(loc="lower left")
    pairs=sorted(historical["oracle"].items())
    b.bar([k for k,r in pairs],[r["eligible"] for k,r in pairs],color=GRAY,label="Eligible")
    b.bar([k for k,r in pairs],[r["ik_endpoints"] for k,r in pairs],color=[ORANGE if r["oracle"] else BLUE
          for k,r in pairs],label="IK endpoints")
    b.set(title="Separate teacher interventions  /  no dispatch",ylabel="Scenes",ylim=(0,125))
    b.legend(loc="lower left")
    plot(fig,directory/"sensors")


if __name__=="__main__":
    base=OUT/"y-probe"
    directory=FIG/"y-probe"
    print(blind_table(base,directory))
    detection(base,directory)
