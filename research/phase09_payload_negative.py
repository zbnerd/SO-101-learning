"""Counterfactual sensor branches at a physical hold. No dispatch, no scene reset."""
from copy import copy
import json
import sys
from time import perf_counter,sleep
import numpy as np
import torch
from phase09_range import rig,parallel,measure,h,Stop
from phase09_sight_task import Sight,view
from phase09_payload_id import labels
from phase09_payload_protocol import development,layout
from phase09_payload_cloud import held,screen,decide
from phase09_lift_control import monitor

OBJ = ("near","jaw_side","under","link","same","rim","path","partial")
FAULT = ("slip","unilateral","loss","noise")


def branch(a,case,pl,estimate):
    t = copy(a.t)
    t.d = copy(a.t.d)
    c = estimate[0]
    poses = dict(near=c+[.035,.010,0],jaw_side=c+[0,.054,.010],
        under=c+[.003,.001,-.047],link=[.113,.003,.0145],same=c+[-.040,0,-.005],
        path=[.177,-.015,.073],rim=np.r_[pl.bin.center+[.097,0],.067],
        partial=c+[.012,-.009,-.046])
    if case in poses:
        t.d.joint("second_block_free").qpos[:] = [*poses[case],1,0,0,0]
    if case=="same":
        # The other cube has the same material for this render only.
        t.m = copy(t.m)
        t.m.geom_matid[t.geoms["second_block"]] = t.m.geom_matid[t.geoms["block"]][0]
    t.mj.mj_forward(t.m,t.d)
    f = a.tape.last_force.copy()
    jaw = t.d.qpos[t.qa[5]]-a.jaw
    if case=="slip":
        jaw += .035
    if case in ("unilateral","loss"):
        f[0] = 0
    if case=="loss":
        f[1] = 0
    if case=="same":
        with t.mj.Renderer(t.m,height=192,width=256) as r:
            packets = view.acquire(t,r,a.seed,401,view.SETS["TSS"])
            truth = {k:labels(t,r,p[0][0]["top"][1])[1] for k,p in packets.items()}
    else:
        packets = view.acquire(t,a.r,a.seed,401,view.SETS["TSS"])
        truth = {k:labels(t,a.r,p[0][0]["top"][1])[1] for k,p in packets.items()}
    if case=="noise":
        z = packets["minus"][0][0]["top"][0]
        z += np.random.default_rng(a.seed).normal(0,.005,z.shape)
    return packets,truth,monitor(f,False,False,jaw)


class Challenge(Sight):
    def transport(self,plan):
        self.go("PLAN_TRANSPORT")
        pl,_,why = plan("B")
        if pl is None:
            raise Stop("no_planner")
        estimate = held(pl)
        start = self.t.d.qpos.copy()
        selected = self.readings[-1]["selected"]
        for case in ("clean",*OBJ,*FAULT):
            packs,truth,alarm = branch(self,case,pl,estimate)
            start_ms = perf_counter()
            checks = {k:screen(p[0],pl.bin,estimate) for k,p in packs.items()}
            cost = 1000*(perf_counter()-start_ms)
            raw = {k:len(v["raw"]) for k,v in checks.items()}
            fused,log = view.fuse(packs,view.SETS["TSS"])
            kept = {k:len(v["kept"]) for k,v in checks.items()}
            score = dict(external=0,deleted=0,robot=0,robot_matched=0,payload=0,filtered=0)
            for key,v in checks.items():
                ids = truth[key]
                external = np.isin(ids,self.t.geoms["second_block"])
                payload = np.isin(ids,self.t.geoms["block"])
                robot = (ids>=0)&~(external|payload|np.isin(ids,np.r_[self.t.geoms["table"],
                    self.t.geoms["square_bin"],self.t.geoms["round_bin"]]))
                for name,flags in dict(external=external,deleted=external & v["removed"],robot=robot,
                    robot_matched=robot & v["arm"],payload=payload,filtered=payload & v["removed"]).items():
                    score[name] += int(flags.sum())
            for mode in "ABCDE":
                reason = alarm or (log["why"] if fused is None else "")
                if not reason:
                    if mode in "AB":
                        reason = "raw" if raw[selected] else "clear"
                    elif mode=="C":
                        reason = "kept" if kept[selected] else "clear"
                    else:
                        reason,_ = decide(checks,selected,mode=="E")
                self.report.append(dict(seed=self.seed,case=case,mode=mode,selected=selected,
                    reason=reason,pass_gate=int(reason=="clear"),ms=cost,raw=sum(raw.values()),
                    residual=sum(kept.values()),unknown=sum(v["px"] for v in checks.values()),
                    top=raw["top"],selected_raw=raw[selected],selected_kept=kept[selected],**score))
            assert np.array_equal(start,self.t.d.qpos)
        raise Stop("diagnostic_only")


def worker(i):
    torch.set_num_threads(1)
    sleep(.5*i)
    rows,report = [],[]
    with rig() as args:
        if i==0:
            (h.OUT/"runtime.json").write_text(json.dumps(dict(mujoco=args[0].mj.__version__,split=sys.argv[1])))
        for group,s in list(development(sys.argv[1]))[i::3]:
            a = Challenge(args,s,"E")
            a.report = report
            rows.append(measure(a,layout(group,s),group,"E")[0])
    return rows,report


if __name__=="__main__":
    parallel(worker,("trials","controls"))
