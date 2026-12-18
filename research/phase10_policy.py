"""Active PPO in OBSERVE. Optional camera recovery and a plan-option bandit after hold."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from phase09_payload_task import Task
from phase09_range import Stop, bins, h
from phase10_env import check_target, choose_view, mask, observation, view, ACTIONS, VETO
from phase10_ppo import Net, select

ROUTES = ("B","C","D","R192")
MODEL = "92276b09a938e21c7fed299bd11b806be4d8902aa8c6e844f27e0d0d32040588"


def frozen():
    path = h.OUT/"active.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==MODEL
    net = Net()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return digest,net.eval()


class Learned(Task):
    def __init__(self,args,seed,k,models,camera):
        super().__init__(args,seed,"D",models,camera)
        self.recover = k in "KVX"
        self.rescan_only = k in "QU"
        self.heuristic = k in "OUV"
        self.fixed_routes = k in "VX"
        self.bandit_train = False
        self.probes = []

    def read_bin(self,t,r,seed,frame):
        if self.c.state!="OBSERVE":
            return super().read_bin(t,r,seed,frame)
        if frame:
            raise Stop("option_exhausted")
        packet,(_,status) = view.observe(t,r,seed,0)
        x = observation(self.robot(),packet,status)
        tic = perf_counter()
        if self.heuristic:
            action = (0 if x[19] else 3 if x[21]>.1 else 1) if mask(x)[0] else 6
            self.summary.update(action=ACTIONS[action],inference_ms=(perf_counter()-tic)*1000)
        else:
            acts,probs,value = select(self.models["ppo"],torch.tensor(x[None]),torch.tensor(mask(x)[None]))
            action = acts[0]
            self.summary.update(action=ACTIONS[action],prob=float(probs[0,action]),value=float(value[0]),
                                inference_ms=(perf_counter()-tic)*1000,
                                probabilities=json.dumps(probs[0].tolist()))
        log = dict(state="OBSERVE",stamp=self.sim,top=status,selected="top",why=status,attempt=0)
        self.readings.append(log)
        try:
            result,key = choose_view(self,packet,status,action)
            if (self.recover or self.rescan_only) and action!=6:
                result,key = self.reobserve(result,key)
        except Stop as exc:
            self.readings.append(dict(log,stamp=self.sim,why=str(exc),attempt=1))
            raise
        b,why = result[1]
        log = dict(log,stamp=self.sim,selected=key,why=why,attempt=1)
        self.readings.append(log)
        if why!="clear":
            raise Stop("bin_"+why)
        log.update(x=b.center[0],y=b.center[1],conf=b.confidence)
        if key!="top":
            self.stack.enter_context(view.shift(t,view.CAMERAS[key]))
        return result

    def reobserve(self,result,key):
        """Only clear, synchronized alternatives. A veto never triggers a blind rotation."""
        b,status = result[1]
        if status in VETO:
            raise Stop("bin_"+status)
        with patch.object(bins,"observe",view.observe):
            if b is not None and status=="clear":
                try:
                    check_target(self,b,key)
                    return result,key
                except Stop as e:
                    if not str(e).startswith("target_"):
                        raise
                    self.summary["rescan"] = str(e)
            packets = view.acquire(self.t,self.r,self.seed,21,view.SETS["TSS"])
            new,info = self.combine(packets,view.SETS["TSS"])
            if not new:
                raise Stop("bin_"+info["why"])
            pooled = new[1][0]
            if b is not None and status=="clear" and (not bins.consistent(b,pooled)
                    or np.linalg.norm(b.center-pooled.center)>.004):
                raise Stop("disagreement")
            hits = []
            for k in view.SETS["TSS"]:
                if packets[k][1][1]!="clear":
                    continue
                try:
                    hits.append((k,check_target(self,pooled,k)))
                except Stop as exc:
                    if not str(exc).startswith("target_"):
                        raise
            if not hits:
                raise Stop("target_no_consensus")
            if any(np.linalg.norm(x-y)>.004 for _,x in hits for _,y in hits):
                raise Stop("target_disagreement")
            # Confirm a single unambiguous new view with an independent camera offset.
            k,center = hits[0]
            if len(hits)==1:
                with view.shift(self.t,.014):
                    match = check_target(self,pooled,k)
                    if np.linalg.norm(center-match)>.004:
                        raise Stop("target_disagreement")
            self.summary.update(extra_views=len(hits),rescan_key=k)
            return (packets[k][0],new[1]),k

    def transport(self,plan):
        if not self.recover:
            return super().transport(plan)
        self.go("PLAN_TRANSPORT")
        b = self.c.observation["bin"]
        tcp = self.robot()[3]
        x = np.r_[1.,4*b.center,4*tcp[:2],4*(b.center-tcp[:2]),
                  4*np.linalg.norm(b.center-tcp[:2]),b.confidence]
        if self.bandit_train:
            for method in ROUTES:
                _,u,why = plan(method)
                if why=="stale":
                    raise Stop(why)
                self.probes.append(dict(seed=self.seed,method=method,why=why,
                    x=json.dumps(x.tolist()),reward=-2. if u is None else 10.-2.*min(1.,len(u)/900)))
            raise Stop("planning_diagnostic")
        if self.fixed_routes:
            order = ROUTES
        else:
            pred = self.models["routing"]@x
            order = [ROUTES[i] for i in np.argsort(-pred,kind="stable")]
            self.summary["q_values"] = json.dumps(pred.tolist())
        self.summary.update(route_action=order[0],route_time=self.sim)
        for i,k in enumerate(order):
            pl,u,why = plan(k)
            if u is not None or why not in ("budget","blocked","envelope","self_table","via_ik"):
                break
            if i==0:
                self.again(why)
        self.summary.update(final_method=k)
        return pl,u,why


def fit(rows):
    if not rows:
        raise ValueError("no safe training opportunities")
    weights = []
    for method in ROUTES:
        batch = [r for r in rows if r["method"]==method]
        X = np.asarray([json.loads(r["x"]) for r in batch])
        y = np.asarray([float(r["reward"]) for r in batch])
        weights.append(np.linalg.solve(X.T@X+.1*np.eye(X.shape[1]),X.T@y))
    matrix = np.array(weights)
    np.save(h.OUT/"routing.npy",matrix)
    return matrix
