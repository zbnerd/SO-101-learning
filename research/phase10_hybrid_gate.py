"""10l. One private CPU job with a fixed admission rule between disjoint cohorts."""
import csv
import json
from pathlib import Path
import subprocess
import sys

from phase10_hybrid_protocol import admit, PILOT, manifest


def promotion(pilot,rows):
    if not pilot["label"]=="pilot" or len(rows)!=18:
        raise ValueError("incomplete pilot")
    for _,s in PILOT:
        group = [r for r in rows if int(r["seed"])==s]
        assert len(group)==3 and {r["policy"] for r in group}==set(pilot["arms"])
        for key in ("initial","scene","close_prefix","close_state"):
            assert len({r.get(key,"") for r in group})==1,(s,key)
        assert all(group[0][key] for key in ("initial","scene"))
    if not all(admit(rows,k) for k in ("E","select")):
        return None
    active = any(r["policy"]=="hybrid" and int(r.get("decisions") or 0)>0 for r in rows)
    arms = ["select"]+(["hybrid"] if admit(rows,"hybrid") and active else [])
    return manifest("selector",arms,"test",choice=pilot["choice"],jaw=pilot["jaw"],
                    correction=pilot["correction"])


def main():
    work = Path("/kaggle/working")
    spec = Path("hybrid.json")
    pilot = json.loads(spec.read_text())
    command = [sys.executable,"-u","phase10_hybrid_roll.py"]
    subprocess.run(command,check=True)
    with (work/"trials.csv").open() as f:
        job = promotion(pilot,list(csv.DictReader(f)))
    (work/"promotion.json").write_text(json.dumps(job,indent=2))
    print("Pilot checked. Admitted",job["arms"] if job else [],flush=True)
    if job:
        for file in work.iterdir():
            if file.is_file() and (file.name.startswith("progress") or file.name in
                    ("events.csv","steps.csv","trials.csv","plans.csv","full.zip","replay.zip",
                     "runtime.json","dose_input.json")):
                file.rename(work/("pilot_"+file.name))
        spec.write_text(json.dumps(job))
        subprocess.run(command,check=True)


if __name__=="__main__":
    main()
