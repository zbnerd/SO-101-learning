"""10j/l. Verify private artifacts, compact 30 Hz traces and paired initial conditions."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import sys
import numpy as np

from phase09_adapt_archive import notebook, verify, key, digest
from phase09_adapt_grid import CARD as GPU_CARD
from phase10_choice import ARMS, METHODS, classify
from phase10_hybrid_baseline import ROOT,OUT,FIG,paired,write,csv_rows
from phase10_hybrid_protocol import TEST, PILOT
from phase10_reward import trace

CHOICE = ROOT/"results/phase10-choice-v1"
CFIG = ROOT/"figures/phase10/choice"


def destinations(tag):
    return (CHOICE,CFIG,"") if tag=="choice" else (OUT,FIG,tag+"_")


def save(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"refuse to replace {path}")
    else:
        path.write_bytes(data)


def collect(base,tag,version=1):
    out,fig,prefix = destinations(tag)
    out.mkdir(exist_ok=True)
    fig.mkdir(parents=True,exist_ok=True)
    combined = (base/"pilotout/promotion.json").is_file() and tag in ("pilot","selector")
    submitted = "pilot" if combined else tag
    rec = notebook(base/submitted,version,[])
    assert rec["private"] and not rec["gpu"]
    assert rec["id"]=="geekdele/so101-phase10-"+("choice-pilot" if tag=="choice" else "hybrid-"+submitted)
    names = ["trials.csv","events.csv","dose_input.json","replay.zip"]
    if tag=="choice":
        names.extend(["curve.csv","validation.csv","choice_gate.json"])
    else:
        names.append("runtime.json")
    folder = base/(submitted+"out")
    source_prefix = ""
    if combined:
        gate = json.loads((folder/"promotion.json").read_text())
        if tag=="pilot" and gate:
            source_prefix = "pilot_"
        rec.update(source_prefix=source_prefix,promotion=gate)
    with ZipFile(folder/(source_prefix+"replay.zip")) as z:
        assert z.testzip() is None
        rec["archive_original"] = digest((folder/(source_prefix+"replay.zip")).read_bytes())
        file = None
        chunks = []
        for entry in z.infolist():
            buf = z.read(entry)
            if not file or stream.tell()+len(buf)>3_300_000:
                if file:
                    file.close()
                stream = BytesIO()
                file = ZipFile(stream,"w")
                chunks.append(stream)
            file.writestr(entry,buf)
        file.close()
        for i,b in enumerate(chunks):
            name = prefix+f"archive{i}.zip"
            data = b.getvalue()
            save(fig/name,data)
            rec["outputs"][name] = digest(data)
    for name in ("steps.csv","plans.csv"):
        if (folder/(source_prefix+name)).exists():
            names.append(name)
    for name in names:
        if name=="replay.zip":
            continue
        assert (source_prefix+name) in (folder/"files.txt").read_text()
        data = (folder/(source_prefix+name)).read_bytes()
        if name=="choice_gate.json":
            # Record the digest, never copy learned parameters into Git.
            card = json.loads(data)
            rec["checkpoint"] = digest(data)
            del card["cards"]
            data = (json.dumps(card,indent=2)+"\n").encode()
            name = "eligibility.json"
        save(out/(prefix+name),data)
        rec["outputs"][prefix+name] = digest(data)
    if tag=="choice":
        verify_choices(json.loads((folder/"choice_gate.json").read_text()))
    if tag in ("pilot","selector"):
        gate = base/"choiceout/choice_gate.json"
        config = json.loads((out/(prefix+"runtime.json")).read_text())["job"]
        assert digest(gate.read_bytes())==config["choice"]
        card = json.loads(gate.read_text())["cards"][0]
        assert card["seed"]==config["selector_seed"]
        for r in csv_rows(out/(prefix+"trials.csv")):
            if r.get("choice"):
                arm,p = classify(np.array(json.loads(r["features"])),card,"ppo")
                assert arm==r["choice"]
                np.testing.assert_allclose(p,json.loads(r["prob"]),atol=1e-10)
    save(out/(prefix+"run.json"),(json.dumps(rec,indent=2)+"\n").encode())


def verify_choices(gate):
    cases = paired(csv_rows(CHOICE/"trials.csv"),24,3)
    assert len({s for s in cases if 3621000<=s<3621018})==18
    assert set(range(3622000,3622006))<=cases.keys()
    assert gate["scenes"]==sorted(v["expert"]["scene"] for v in cases.values())
    rows = csv_rows(CHOICE/"validation.csv")
    assert len(rows)==6*len(METHODS)*3
    assert len({(r["train_seed"],r["seed"],r["method"]) for r in rows})==len(rows)
    for card in gate["cards"]:
        seed = card["seed"]
        rng = np.random.default_rng(seed)
        for r in rows:
            if int(r["train_seed"])!=seed:
                continue
            ctx = cases[int(r["seed"])]
            assert ctx["expert"]["subset"]=="validation"
            f = ctx["expert"]["features"]
            k,p = classify(np.array(json.loads(f)),card,r["method"],rng) if f else (None,np.zeros(3))
            assert r["arm"]==(k or "not_reached")
            np.testing.assert_allclose(p,json.loads(r["prob"]))
            assert all(r[key]==ctx[k or "expert"][key] for key in ("complete","incident","reason"))
    assert len(csv_rows(CHOICE/"curve.csv"))==120


def load(tag):
    out,fig,prefix = destinations(tag)
    rec = json.loads((out/(prefix+"run.json")).read_text())
    for f,h in rec["outputs"].items():
        assert digest(((fig if f.endswith(".zip") else out)/f).read_bytes())==h
    assert json.loads((out/(prefix+"dose_input.json")).read_text())["card"]==GPU_CARD
    rows = csv_rows(out/(prefix+"trials.csv"))
    if tag!="choice":
        runtime = json.loads((out/(prefix+"runtime.json")).read_text())
        job = runtime["job"]
        assert job["label"]==tag and np.isclose(runtime["dt"],1/600)
        scenes = (TEST if job["mode"]=="test" else PILOT)[job["shard"]::job["count"]]
        expected = {(g,s,k) for g,s in scenes for k in job["arms"]}
        assert len(rows)==len(expected) and set(map(key,rows))==expected
        paired(rows,len(scenes),len(job["arms"]))
    else:
        paired(rows,24,3)
    steps = defaultdict(list)
    if prefix+"steps.csv" in rec["outputs"]:
        for r in csv_rows(out/(prefix+"steps.csv")):
            steps[r["track"]].append(r)
    table = {r["track"]:r for r in rows}
    assert steps.keys()<=table.keys()
    tracks = {}
    for name in rec["outputs"]:
        if not name.endswith(".zip"):
            continue
        with ZipFile(fig/name) as archive:
            for f in archive.namelist():
                r = table[f.removesuffix(".npz")]
                assert key(r) not in tracks
                with np.load(BytesIO(archive.read(f)),allow_pickle=False) as fp:
                    d = dict(fp)
                verify(r,d)
                assert np.isclose(trace(r)[-1]["total"],float(r["reward"]))
                actions = steps[r["track"]]
                actual = [x for x in actions if int(x["applied"])]
                assert len(actual)==int(r["learned"]) and bool(actions)==bool(int(r["delegated"]))
                for a in actual:
                    assert a["start"]=="jaw" and a["decision"]=="clear" and a["stage"]=="close"
                    frame = int(a["frame"])
                    assert d["state"][frame]=="GRASP"
                    assert np.isclose(d["command"][frame,5],float(a["jaw_cmd"]),atol=1e-7)
                    if a.get("jaw_delta"):
                        assert abs(float(a["jaw_delta"]))<=.0006
                        assert np.isclose(float(a["jaw_base"])+float(a["jaw_delta"]),float(a["jaw_cmd"]))
                tracks[key(r)] = dict(**d,meta=r,readings=[],actions=actions)
    assert len(rows)==len(tracks)
    return tracks


def matched(tracks):
    cases = paired([d["meta"] for d in tracks.values()],120,len(tracks)//120)
    for g,s in TEST:
        assert set(cases[s])==set(cases[TEST[0][1]])
        same = [r for k,r in cases[s].items() if k not in ("A",)]
        for field in ("close_prefix","close_state"):
            assert len({r.get(field,"") for r in same})==1,(s,field)
        for r in same:
            d = tracks[key(r)]
            idx = [int(a["frame"]) for a in d["actions"] if int(a["applied"])]
            if idx:
                np.testing.assert_array_equal(d["command"][idx,:5],tracks[g,s,"E"]["command"][idx,:5])
    return cases


if __name__=="__main__":
    for tag in sys.argv[2:]:
        collect(Path(sys.argv[1]),tag)
        print(tag,len(load(tag)))
