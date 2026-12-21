"""Post-hoc only. A cleared pose says nothing about the rest of the swept path."""
from collections import Counter

import numpy as np

from phase09_pitch_cpu import read, save
from phase09_pitch_ycpu import OUT, FIG
from phase09_pitch_plots import plt, BLUE, TEAL, ORANGE, GRAY, save as plot


def join(cases, measured):
    expected = {(r["scene"], r["seed"]):r for r in cases}
    if len(expected) != len(cases):
        raise ValueError("Repeated pose")
    for item in measured:
        reference = expected.pop((item["scene"], item["seed"]))
        if any(item[k] != v for k,v in reference.items()) or item["dispatch"]!="0":
            raise ValueError("Pose or dispatch mismatch")
        lower,upper,original = [float(item[k]) for k in ("minimum_mm","upper_mm","raw_mm")]
        if not 0 <= lower <= upper+1e-7 or not np.isfinite(upper):
            raise ValueError("Invalid bracket")
        if not np.isclose(original,float(item["prior_mm"]),atol=1e-4,rtol=0):
            raise ValueError("Initial pose distance not reproduced")
        contact = item["contact_mm"]
        status = ("penetration" if contact and float(contact)<0 else "above_margin" if lower>8.0001
                  else "within_margin" if upper<=8 else "uncertain")
        if status != item["status"]:
            raise ValueError("Inconsistent safety label")
    if expected:
        raise ValueError("Missing poses")


def counts(rows):
    zero = [r for r in rows if float(r["raw_mm"])==0]
    def kind(items):
        return Counter(r["status"] for r in items)
    regions = {}
    for k in ("gap_mm","obb_mm","teacher_obb_mm"):
        available = [r for r in rows if r[k]]
        regions[k] = dict(n=len(available), over_8=kind([r for r in available if float(r[k])>8]))
    return dict(n=len(rows), total=kind(rows), zero=kind(zero), gap=regions,
                maximum_width_mm=max(float(r["upper_mm"])-float(r["minimum_mm"]) for r in rows),
                closest_link=Counter(r["link"] for r in rows),
                raw_zero_with_positive_lower_bound=sum(float(r["minimum_mm"])>0.001 for r in zero))


def main():
    folder = OUT/"y-dev"
    measured = read(folder/"clearance_posthoc.csv")
    join(read(OUT/"clearance_cases.csv"),measured)
    first = {r["scene"] for r in read(OUT/"y-probe/first.csv") if r["same"]=="1"}
    zone = [r for r in measured if r["gate"]=="blind_zone" and r["source"]=="9s E"]
    shared = [r for r in zone if r["scene"] in first]
    sweep = [r for r in measured if r["gate"]=="blind_sweep" and r["source"]=="9s E"]
    extra = [r for r in measured if r["source"]=="development"]
    assert tuple(map(len,(zone,shared,sweep,extra)))==(43,29,2,2)
    groups = {"9s_E_zone":zone,"9s_FG_zone":shared,"9s_E_sweep":sweep,"development":extra}
    save(folder/"clearance_summary.json",{k:counts(v) for k,v in groups.items()})
    for key,group in groups.items():
        info = counts(group)
        print(key,info["total"],"raw zero",info["zero"],info["gap"]["obb_mm"])
    palette = dict(penetration=ORANGE,within_margin=BLUE,above_margin=TEAL,uncertain=GRAY)
    labels = ["Contact penetration","Within 8 mm","Above 8 mm","Unresolved"]
    fig,ax = plt.subplots(figsize=(9,4.2),layout="constrained")
    ordered = sorted(zone,key=lambda r: float(r["minimum_mm"]))
    for (k,c),name in zip(palette.items(),labels):
        pts = [(i,float(r["minimum_mm"])) for i,r in enumerate(ordered,1) if r["status"]==k]
        if pts:
            ax.scatter(*zip(*pts),s=25,color=c,label=name)
    raw = [float(r["raw_mm"]) for r in ordered]
    ax.scatter(range(1,len(zone)+1),raw,marker="x",s=20,color="#35344a",label="Raw MuJoCo distance")
    ax.axhline(8,ls="--",color="0.45",lw=1)
    ax.set(xlabel="Rejected starting pose, sorted by lower bound",ylabel="Distance (mm)")
    ax.set_title("Starting pose only  /  Phase 9s E · 43 blind_zone cases")
    ax.legend(frameon=False,ncol=2,loc="upper left",fontsize=9)
    plot(fig,FIG/"y-dev"/"initial_margin")


if __name__=="__main__":
    main()
