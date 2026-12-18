"""9p-e frozen jaw-only paired evaluation. No retries into an expert jaw command."""
import json
from time import sleep

import cv2
import torch

from phase09_compare import LIMIT, h, parallel, rig
from phase09_grasp_handoff import Handoff
from phase09_place_view import sequence, write_movie
from phase09_scale_roll import policy, read

FIRST = 2963000


def movie(t,r,tape,kind,done):
    panel = []
    for i,d in enumerate(sequence(t,tape)):
        if i%2 and i+1<len(tape.frames):
            continue
        r.update_scene(d,camera="front",scene_option=t.opts)
        im = cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
        im = cv2.resize(im,(448,336))
        f = tape.frames[i]
        stage = f["fsm"] if i+1<len(tape.frames) else ("SUCCESS" if done else "INCOMPLETE")
        cv2.rectangle(im,(0,0),(447,34),(20,20,20),-1)
        cv2.putText(im,f"{kind.upper()}   {i/30:.1f}s   {stage}",(8,23),
                    cv2.FONT_HERSHEY_SIMPLEX,.57,(140,235,180),1,cv2.LINE_AA)
        panel.append(im)
    return panel


@torch.inference_mode()
def worker(index):
    torch.set_num_threads(1)
    sleep(index*.8)
    models = {k:read(k+"_100")[1] for k in ("bc","act")}
    noise = torch.randn(LIMIT,8,6,generator=torch.Generator().manual_seed(policy.models.NOISE))
    rows = []
    with rig() as args:
        t = args[0]
        with t.mj.Renderer(t.m,height=96,width=128) as camera:
            for seed in range(FIRST+index,FIRST+12,3):
                streams = []
                for kind in ("fsm","bc","act"):
                    a = Handoff(*args,seed)
                    a.connect("fsm" if kind=="fsm" else "jaw",kind,models.get(kind),camera,noise)
                    rec,tape = a.perform(home=True)
                    entry = a.entries.get("close",{})
                    if kind=="fsm":
                        reference = entry
                    assert entry==reference
                    result = tape.audit.result(rec["end"]=="COMPLETE" and not (
                        rec["unexpected"] or rec["drop"] or rec["collision"]))
                    row = dict(seed=seed,policy=kind,shape=rec["shape"],entered=int(bool(entry)),
                               **entry,issued=len(a.records),fallback=0,retries=rec["retries"],
                               sim_s=a.sim,wall_s=rec["elapsed"],reason=rec["reason"],
                               stop=rec["end"],collision=rec["collision"],drop=rec["drop"],
                               unexpected=rec["unexpected"],recontact=rec.get("recontact",0),
                               strict=rec["strict"],v_peak=rec["v_peak"],a_peak=rec["a_peak"],
                               physical=rec["physical"],transfer=rec["transfer"],**result)
                    rows.append(row)
                    print(row,flush=True)
                    if seed==FIRST and tape.frames:
                        streams.append(movie(t,args[1],tape,kind,row["complete"]))
                if len(streams)==3:
                    meta = write_movie("jaw_compare",streams)
                    (h.OUT/"jaw_video.json").write_text(json.dumps(dict(seed=seed,**meta)))
    return (rows,)


if __name__=="__main__":
    parallel(worker,("jaw_test",))
