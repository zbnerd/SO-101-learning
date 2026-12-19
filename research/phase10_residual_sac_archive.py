"""Audit version 3. Only metrics and the 30 Hz integrity check leave Kaggle."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from phase10_residual_archive import cfg, OUT, read, notebook, digest, validate, verify, write


def match(old,new):
    if new["policy"]!="S"+old["policy"][1:] or not old["policy"].startswith("R"):
        raise ValueError("missing matched residual PPO")
    for field in ("seed","initial","scene","shape","group","lower_state","lower_prefix",
                  "replica","force_weight","batch"):
        if old.get(field)!=new.get(field):
            raise ValueError("mismatched "+field)
    if old["split"]!=new["split"] or old["split"] not in ("train","validation"):
        raise ValueError("split")
    if new["split"]=="train" and float(new["force_weight"])!=0.:
        raise ValueError("force ablation is not the matched control")


def compare(rows,split):
    reference = {r["track"]:r for r in read(OUT/(split+".csv")) if r["policy"].startswith("R")}
    labels = ["R0","R1","R2"] if split=="train" else ["R"]
    # Reuse the PPO guard auditor which checks bounds, energy and applied derivatives.
    validate([dict(r,policy="R"+r["policy"][1:]) for r in rows],split,labels)
    pairs = []
    for s in rows:
        r = reference[s["track"].replace("_S","_R")]
        match(r,s)
        pair = dict(split=split,seed=s["seed"],replica=s.get("replica",""),group=s["group"],
                    track=s["track"],ppo=r["track"],same_physics=int(r["sha256"]==s["sha256"]),
                    ppo_stop=r["reason"],sac_stop=s["reason"])
        for field in ("score","reward","lower_delta","close_delta","peak_pad_n","prelift_push_mm",
                      "grip_drift_mm","qualified","hold","duration","elapsed","complete","strict_complete"):
            if s.get(field) and r.get(field):
                pair["delta_"+field] = float(s[field])-float(r[field])
        pairs.append(pair)
    return pairs


def check(train,updates,release):
    assert len(train)==release["train_records"]==72
    assert release["safety_audit"] is False
    assert release["sigma"]==cfg.SIGMA and release["alpha"]==.2 and release["tau"]==.05
    assert len(updates)==12
    assert Counter((int(r["replica"]),int(r["batch"])) for r in updates)==Counter(
        (s,i) for s in cfg.SEEDS for i in range(4))
    decisions = 0
    for u in updates:
        group = [r for r in train if r["replica"]==u["replica"]]
        b = int(u["batch"])
        steps = [int(r["decisions"]) for r in group if int(r["batch"])==b]
        assert len(steps)==6 and sum(steps)==int(u["decisions"])
        assert sum(int(r["decisions"]) for r in group if int(r["batch"])<=b)==int(u["replay"])
        if sum(steps):
            assert all(np.isfinite(float(u[key])) for key in ("actor_loss","critic_loss","target","entropy"))
        decisions += sum(steps)
    assert decisions==release["decisions"]
    pairs = compare(train,"train")
    ids = {r["track"] for r in train if r["batch"]=="0"}
    assert len(ids)==18 and sum(p["same_physics"] for p in pairs if p["track"] in ids)==release["first_matches"]
    safe = not any(cfg.incident(r) or int(r.get("recontacts") or 0) for r in train)
    assert release["validated"]==(safe and release["first_matches"]==18)
    return pairs


def archive(raw,version):
    out = raw.with_name(raw.name+"out")
    info = dict(notebook(raw,out),version=version)
    release = json.loads((out/"sac_protocol.json").read_text())
    gate = json.loads((out/"residual_gate.json").read_text())
    listing = {s.split()[0] for s in (out/"files.txt").read_text().splitlines() if s.strip()}
    assert {"S.pt","R.pt","replay.zip","full.zip","proposals.zip","residual.pt"}<=listing
    assert all(f"checkpoint_S_{i}_{j}.pt" in listing for i in range(3) for j in range(4))
    assert gate["eligible"]=="R" and gate["exact_model"] and not gate["unsafe"]
    assert (out/"residual_gate.json").read_bytes()==(OUT/"v2_residual_gate.json").read_bytes()
    assert gate["weights_sha256"]==json.loads((OUT/"freeze.json").read_text())["sha256"]["residual.pt"]
    assert (out/"updates.csv").read_bytes()==(OUT/"updates.csv").read_bytes()
    baseline = read(out/"train.csv")
    assert len(baseline)==gate["matched"]==144
    assert {r["track"]:r["sha256"] for r in baseline}=={
        r["track"]:r["sha256"] for r in read(OUT/"train.csv")}
    train = read(out/"sac_train.csv")
    updates = read(out/"sac_updates.csv")
    pairs = check(train,updates,release)
    all_rows = [*baseline,*train]
    expected = ["sac_train.csv","sac_updates.csv","sac_protocol.json"]
    if release["validated"]:
        rows = read(out/"sac_validation.csv")
        pairs += compare(rows,"validation")
        assert cfg.eligible(rows)==release["pilot_clear"]
        assert sum(int(r["complete"]) for r in rows)==release["complete"]
        assert sum(int(r["strict_complete"]) for r in rows)==release["strict"]
        expected += ["sac_validation.csv","sac_events.csv"]
        all_rows += rows
    with ZipFile(out/"replay.zip") as z:
        assert z.testzip() is None
        assert set(z.namelist())=={r["track"]+".npz" for r in all_rows}
        for r in all_rows:
            with np.load(BytesIO(z.read(r["track"]+".npz")),allow_pickle=False) as frames:
                verify(r,dict(frames))
    for name in (*expected,"residual_gate.json","train.csv","updates.csv"):
        assert name in listing
        content = (out/name).read_bytes()
        info["outputs"][name] = digest(content)
        if name.startswith("sac_"):
            (OUT/name).write_bytes(content)
    info.update(tracks=len(all_rows),matched_ppo=len(baseline))
    write("sac_pairs",pairs)
    (OUT/"sac_run.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    archive(Path(sys.argv[1]),int(sys.argv[2]))
