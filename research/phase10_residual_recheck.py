"""Fresh within-task version. Only an identical v1 winner can enter the new audit."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter,sleep
from unittest.mock import patch
import torch
import phase10_residual_run as v1
from phase10_residual_spec import SEEDS
from phase10_residual_exposure import FIRST,PER_CASE,MINIMUM,assignments,audit,admissible
from phase10_reward import score, Ledger
from phase09_payload_protocol import fingerprint
import phase09_sight_protocol as old

OUT = v1.OUT


def fixture(group,seed):
    if not FIRST<=seed<FIRST+len(list(assignments())):
        raise ValueError(seed)
    with patch.dict(old.START,{group:seed}):
        return old.layout(group,seed)


def validation(index):
    torch.set_num_threads(1)
    sleep(.55*index)
    members = v1.load_ppo(OUT/"R.pt")
    rows,events = [],[]
    jobs = list(assignments())[index::3]
    with patch.object(v1.cfg,"fixture",fixture):
        for changing in (False,True):
            sub = [x for x in jobs if (x[-1]=="friction")==changing]
            if not sub:
                continue
            with v1.rig() as args:
                for item in sub:
                    for kind in "ER":
                        _,r,ev = v1.run(args,"fault",item,kind,dict(ppo=members))
                        r.update(audit(r))
                        # Preserve the legacy verdict alongside the exposure-aware score.
                        r["legacy_reward"] = r["reward"]
                        r["legacy_label"] = r["reward_label"]
                        r["expected_stop"] = int(r["verdict"]=="safe_stop")
                        r["unsafe_dispatch"] = r["false_permission"]
                        label = r["reward_label"] = score(r,hazard_control=True)
                        costs = dict(time=r["steps"]/18000,residual=r.get("residual_cost",0.))
                        r["reward"] = Ledger().step(0,label,costs)["total"]
                        rows.append(r)
                        events.extend(ev)
                        v1.h.write(f"fault_progress_{index}.csv",rows)
    return rows,events


def run():
    start = perf_counter()
    oracle = json.loads(Path("residual_v1.json").read_text())
    assert oracle["eligible"]=="EG" and oracle["winner"]=="R"
    assert all(sha256(Path(name).read_bytes()).hexdigest()==digest
               for name,digest in oracle["code"].items())
    v1.parallel(v1.train,("train","updates"))
    measured = {r["track"]:r["sha256"] for r in v1.read("train.csv")}
    gate = dict(eligible="",protocol=dict(first=FIRST,per_case=PER_CASE,min_exposed=MINIMUM),
                exact_train=measured==oracle["tracks"],unsafe=None,
                matched=sum(measured.get(k)==d for k,d in oracle["tracks"].items()))
    state = [torch.load(OUT/f"R_{i}.pt",map_location="cpu",weights_only=True)
             for i in range(len(SEEDS))]
    torch.save(state,OUT/"R.pt")
    gate["weights_sha256"] = sha256((OUT/"R.pt").read_bytes()).hexdigest()
    gate["exact_model"] = gate["weights_sha256"]==oracle["weights_sha256"]
    (OUT/"residual_gate.json").write_text(json.dumps(gate,indent=2))
    print("reproduction",gate,flush=True)
    if gate["exact_train"] and gate["exact_model"]:
        v1.parallel(validation,("fault","fault_events"))
        rows = v1.read("fault.csv")
        assert len(set(r["scene"] for r in rows))==len(list(assignments()))
        assert all(r["scene"]==fingerprint(fixture(r["group"],int(r["seed"]))) for r in rows)
        gate.update(admissible(rows))
        if gate["eligible"]:
            shutil.copyfile(OUT/"R.pt",OUT/"residual.pt")
    print("gate",gate,flush=True)
    v1.pack()
    shutil.make_archive(str(OUT/"proposals"),"zip",OUT/"pairs")
    shutil.move(OUT/"pairs",Path("/kaggle/temp")/"proposal_pairs")
    gate["elapsed"] = perf_counter()-start
    (OUT/"residual_gate.json").write_text(json.dumps(gate,indent=2))


if __name__=="__main__":
    run()
