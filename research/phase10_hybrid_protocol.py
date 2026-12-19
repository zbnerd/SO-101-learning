"""10l. No trial labels, only precommitted fixture assignments and eligibility checks."""
from hashlib import sha256
from pathlib import Path
import json

GROUPS = ("narrow","cube","bin","both")
BASE = ("A","D","E","scratch","transfer")
ROUTES = ("route","route_ft")
RESIDUAL = ("jaw_ppo","jaw_sac")
MIX = ("select","hybrid")
TEST = [(g,3641000+i*1000+j) for j in range(30) for i,g in enumerate(GROUPS)]
PILOT = [("narrow",3640000+j) for j in range(6)]
ADDITIONAL = ("ft50","ft100")
OLD = Path(__file__).resolve().parents[1]/"results"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def admit(rows, method):
    group = [r for r in rows if r["policy"]==method]
    return (sorted(int(r["seed"]) for r in group)==[s for g,s in PILOT]
            and any(int(r["complete"]) for r in group)
            and not any(int(r["incident"]) for r in group))


def manifest(label, policy, jobs, n=1, shard=0, jaw=None, choice=None, gpu=None, correction=None):
    if not 0<=shard<n or jobs not in ("dev","test") or len(set(policy))!=len(policy) or not policy:
        raise ValueError("invalid batch")
    if not set(policy)<=set(BASE+ROUTES+RESIDUAL+MIX+ADDITIONAL):
        raise ValueError("unknown delegation")
    if "hybrid" in policy and (not correction in RESIDUAL or not choice or not jaw):
        raise ValueError("combined validation required")
    if set(policy)&set(ADDITIONAL) and not gpu:
        raise ValueError("missing saved GPU receipt")
    seeds = PILOT if jobs=="dev" else TEST
    return dict(label=label,mode=jobs,arms=policy,scenes=seeds[shard::n],shard=shard,count=n,
                jaw=jaw,choice=choice,gpu=gpu,correction=correction,seconds=30,
                physics_hz=600,commands_hz=30,selector_seed=43)


def frozen_gates():
    q = json.loads((OLD/"phase09-payload-v1/runs.json").read_text())
    r = json.loads((OLD/"phase09-adapt-v1/grid_freeze.json").read_text())
    assert all(m in q["freeze"]["eligible"] for m in "ADE")
    assert all("diffusion_"+k+"_17_43_jaw" in r["eligible"] for k in ("scratch","full"))
    return {name:digest(OLD/name) for name in ("phase09-payload-v1/runs.json",
                                               "phase09-adapt-v1/grid_freeze.json")}
