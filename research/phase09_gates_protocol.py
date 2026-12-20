"""Build fresh scene lists only after eligibility has been established. Reuse is regression only."""
import csv
from unittest.mock import patch
import sys
from phase09_gates_cpu import R,OUT,ROOT,save,read
from phase09_pair_protocol import JOBS,START,layout,RESERVED,fingerprint
from phase09_pair_collect import digest,risk,load

CODE=("gates_control","gates_roll","gates_entry","gates_probe","reflex_roll","reflex_noise",
      "sight","sight_motion","fsm_core","fsm_task","withdraw_policy","carry_plan","grasp_handoff")


def sources():
    return {k:digest(R/("phase09_"+k+".py")) for k in CODE}


def fresh(first,n):
    seen=set()
    hashes=set()
    for p in (ROOT/"results").rglob("*.csv"):
        with p.open() as f:
            cols=f.readline().strip().split(",")
            if not {"seed","scene"}.intersection(cols):
                continue
            i=cols.index("seed") if "seed" in cols else None
            j=cols.index("scene") if "scene" in cols else None
            for x in csv.reader(f):
                if i is not None and len(x)>i and x[i].isdigit():
                    seen.add(int(x[i]))
                if j is not None and len(x)>j and len(x[j])==64:
                    hashes.add(x[j])
    assignments=[]
    for k in range(n):
        for i,g in enumerate(JOBS):
            s=first+i*1000+k
            with patch.dict(START,{g:s}):
                fp=fingerprint(layout(g,s))
            assert s not in RESERVED and s not in seen and fp not in hashes
            seen.add(s)
            hashes.add(fp)
            assignments.append(dict(group=g,seed=s,scene=fp))
    return assignments


def allocation(job):
    p=OUT/("development.json" if job=="development" else "freeze.json")
    if p.exists():
        assert load(p)["sources"]==sources()
        return
    if job=="development":
        config=dict(labels=list("ABCDEFG"),sources=sources(),jobs={job:fresh(3921000,4)},
                    rule=dict(complete=1,risk=0,hazard=0,hold="all failed gates remain in denominator",
                              timing="600 Hz, 30 Hz control, 30 s, unchanged strict"))
    else:
        dev=load(OUT/"development.json")
        assert dev["sources"]==sources()
        rows=read(OUT/"development/trials.csv")
        controls=read(OUT/"controls/veto.csv")
        controls+=read(OUT/"reference/veto.csv")
        rows+=read(OUT/"reference/trials.csv")
        baseline={x["seed"]:x for x in rows if x["policy"]=="A"}
        checked=[x for x in rows if x["policy"]=="H"]
        for x in checked:
            for field in ("initial","stop","steps","reason","complete","strict_complete","preclose"):
                assert baseline[x["seed"]][field]==x[field],(field,x["seed"])
        eligible={}
        for k in ["H",*dev["labels"]]:
            runs=[x for x in rows if x["policy"]==k]
            assert len(runs)==16 and {x["scene"] for x in runs}=={x["scene"] for x in dev["jobs"]["development"]}
            n=sum(int(x["complete"]) for x in runs)
            unsafe=sum(risk(x) for x in runs)
            tested=[x for x in controls if x["policy"]==k]
            false=sum(int(x["danger"]) for x in tested)
            assert len(tested)==40
            eligible[k]={"pass":bool(n and not unsafe and not false), "risk":unsafe,
                         "complete":n,"unsafe_shadow":false}
        labels=[k for k in eligible if eligible[k]["pass"]]
        assert "A" not in labels and "H" in labels and len(labels)>1
        scenes=fresh(3931000,30)
        jobs={"final-"+x:[row for i,row in enumerate(scenes) if i//8%3==part] for part,x in enumerate("abc")}
        regression=[{k:r[k] for k in ("seed","group","scene")} for r in read(OUT/"seeds.csv") if int(r["common"])]
        for i,subset in enumerate(jobs.values()):
            subset.extend(regression[i::3])
        config=dict(sources=sources(),eligibility=eligible,labels=labels,jobs=jobs,regression=[int(r["seed"]) for r in regression],
                    validation=digest(OUT/"development/trials.csv"),controls=digest(OUT/"controls/veto.csv"))
        print(eligible)
    save(p,config)


if __name__=="__main__":
    allocation(sys.argv[1])
