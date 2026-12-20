"""Audit only saved small summaries, never open private simulation payloads locally."""
import json
import math
from collections import Counter
from phase09_gates_analysis import load, write, save, OUT, FIG, plt
from phase09_expert import unique_split


def read(path):
    return json.loads((OUT/path).read_bytes())


def quality():
    source=read("dataset_manifest.json")["episodes"]
    fixed={row["seed"]:row for row in read("records.json")["pilot"]}
    reserved={int(row["seed"]) for row in load("seeds")}
    reserved.update(read("planning.json")["seeds"])
    for group in read("freeze.json")["jobs"].values():
        reserved.update(int(row["seed"]) for row in group)
    unique_split(source,reserved)
    assert len(source)==20 and len({r["scene"] for r in source})==len(source)
    converted={r["id"]:r for r in load("compress/compression")}
    assert set(converted)=={x["id"] for x in source}
    parts=[]
    for split in ("train","validation","test","regression"):
        items=[x for x in source if x["split"]==split]
        views=Counter()
        for x in items:
            r=converted[x["id"]]
            assert x["frames"]==1+math.ceil(x["physics"]/20)
            assert x["strict"]<=x["task_complete"]<=x["complete"]
            assert r["split"]==split and r["hash"]==x["sha256"]
            if split!="regression":
                assert x["scene"]==fixed[x["seed"]]["scene"] and split==fixed[x["seed"]]["split"]
                assert x["seed"] not in reserved and int(r["G"])==x["frames"]-1
            else:
                assert not any(int(r[t]) for t in "ABCFGH")
            if not x["task_complete"]:
                assert not any(int(r[t]) for t in "ABCF")
            views.update({tag:int(r[tag]) for tag in "ABCDEFGH"})
        parts.append(dict(split=split,episodes=len(items),complete=sum(x["task_complete"] for x in items),
                     strict=sum(x["strict"] for x in items),zero_steps=sum(x["physics"]==0 for x in items),
                     steps=sum(x["physics"] for x in items),**views))
    write(OUT/"split_quality.csv",parts)
    workloads=[]
    for name in ("ledger","chain","tilts","graph","branch","calibrated","holdout"):
        path=OUT/name/"inventory.json"
        if not path.exists():
            continue
        inventory=read(path)
        sizes=load(name+"/sizes")
        assert len(sizes)==len(inventory["episodes"])
        cols=("rgb","depth","seg","physics","plans","truth","sensor","labels","contact")
        volumes={k:sum(int(r.get(k+"_bytes") or 0) for r in sizes) for k in cols}
        total=sum(int(r["size"]) for r in sizes)
        assert total==inventory["bytes"]==sum(volumes.values())
        steps=sum(int(r["steps"]) for r in sizes)
        cases=[x for x in sizes if int(x["steps"])==0]
        workloads.append(dict(job=name,kind="physics" if steps else "planning",episodes=len(sizes),
                         no_steps=len(cases),steps=steps,payload=total,**volumes))
    write(OUT/"recorded_bytes.csv",workloads)
    save(OUT/"quality.json",dict(schema="9u.1",paired_pilot=10,regression=10,distinct_scenes=len(source),
         compared_external_seeds=len(reserved),reread_files=read("dataset_manifest.json")["remote_packed_reread"],
         partitions=parts,views_only=True,observed_physical_regrasp=0,observed_physical_relocation=0,
         warnings=["no successful validation or test expert window","regression excluded from training",
                   "separate runs repeat scenes","bytes exclude manifests and secondary converted copies"]))
    fig,ax=plt.subplots(figsize=(9.5,4.7),layout="constrained")
    for i,w in enumerate(workloads):
        start=0
        dims=[w["rgb"],w["depth"],w["plans"],w["physics"]+w["contact"]]
        dims.append(w["payload"]-sum(dims))
        for title,val,color in zip(("RGB","Depth","Planning","Physics + contact","Other incl. labels"),
                  dims,("#215477","#11816f","#e29c40","#a55444","#9baab4")):
            ax.barh(i,val/1e6,left=start,height=.62,color=color,label=title if i==0 else None)
            start+=val/1e6
        ax.text(start+4,i,f"{start:.1f}",va="center")
    ax.set_yticks(range(len(workloads)),[f"{w['job']}  ({w['episodes']})" for w in workloads])
    ax.invert_yaxis()
    ax.set_xlim(0,max(w["payload"] for w in workloads)*1.19e-6)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.set_xlabel("Stored MB, excluding manifests and converted copies")
    ax.set_title("Private source files by run   |   scenarios can repeat across runs",loc="left",pad=12)
    ax.legend(loc="lower left",ncol=5,bbox_to_anchor=(0,-.31),frameon=False,fontsize=9)
    fig.savefig(FIG/"recorded_bytes.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    quality()
