"""Phase 9n private CPU. Separate supervised samples from the episode audit."""
from time import perf_counter, sleep
import hashlib
import sys
import numpy as np
from phase09_fsm import signature, parallel, rig, h
from phase09_fsm_task import Task
from phase09_place_view import sequence

# Increasing, disjoint, interleaved bin types. The six development attempts are excluded.
SPLITS = {"probe":(2900000,6), "train_a":(2910000,66), "train_b":(2910100,66),
          "validation":(2920000,14)}


def capture(t, renderer, tape, seed):
    start = perf_counter()
    rgb = np.empty((len(tape.frames),2,96,128,3), np.uint8)
    for i,d in enumerate(sequence(t,tape)):
        for j,name in enumerate(h.sim.CAMERAS):
            renderer.update_scene(d,camera=name,scene_option=t.opts)
            renderer.scene.flags[t.mj.mjtRndFlag.mjRND_SHADOW] = 0
            rgb[i,j] = renderer.render()
    times = np.array([f["time"] for f in tape.frames])
    cmds = np.asarray(tape.actions).reshape(-1,20,6)
    path = h.OUT/f"episode_{seed}.npz"
    np.savez_compressed(path,rgb=rgb,timestamp=times,q=np.array(tape.qpos)[:,t.qa],
                        v=np.asarray(tape.qvel),action=cmds[:,-1],subcommands=cmds)
    with np.load(path,allow_pickle=False) as f:
        assert np.array_equal(f["rgb"],rgb) and rgb.std(axis=(2,3,4)).min()>1
        assert np.array_equal(f["subcommands"],cmds) and np.array_equal(f["action"],cmds[:,-1])
        assert all(len(f[k])==len(times) for k in ("q","v","action","rgb"))
        assert np.allclose(times,np.arange(len(times))*20*t.m.opt.timestep,atol=1e-8,rtol=0)
    return dict(file=path.name,frames=len(rgb),bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),capture_s=perf_counter()-start)


def collect(index):
    split = sys.argv[1]
    first,n = SPLITS[split]
    rows = []
    saved = 0
    sleep(.7*index)
    with rig() as inputs:
        t = inputs[0]
        with t.mj.Renderer(t.m,height=96,width=128) as renderer:
            for seed in range(first+index,first+n,3):
                rec,tape = Task(*inputs,seed).perform(home=True)
                eligible = rec["end"]=="COMPLETE" and rec["strict"] and rec["home"]
                row = {k: rec.get(k,"") for k in ("seed","shape","end","reason","retries",
                      "physical","strict","home","elapsed","duration","push_mm","guard_ms")}
                row.update(split=split,accepted=int(eligible),**signature(tape))
                if eligible:
                    row.update(capture(t,renderer,tape,seed))
                    saved += 1
                rows.append(row)
                print(split,seed,rec["end"],row.get("bytes",0),flush=True)
                if split.startswith("train_") and saved==18:
                    break
    return (rows,)


if __name__=="__main__":
    parallel(collect,("expert_"+sys.argv[1],))
