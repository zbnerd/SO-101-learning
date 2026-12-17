"""Time the frozen depth path, alternating paired measurements without changing the policy."""
from dataclasses import fields
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import phase09_select as trial
from phase09_select import h, policy, scene


class TimedTable(scene.Table):
    depth_only = False

    def capture(self, renderer, truth=False, camera="top"):
        assert not truth
        start = perf_counter()
        if not self.depth_only:
            data = super().capture(renderer,camera=camera)
        else:
            mj_id = self.m.camera(camera).id
            renderer.enable_depth_rendering()
            try:
                renderer.update_scene(self.d,camera=camera,scene_option=self.opts)
                depth = renderer.render()
            finally:
                renderer.disable_depth_rendering()
            cam = scene.ins.Camera(self.d.cam_xpos[mj_id].copy(),self.d.cam_xmat[mj_id].reshape(3,3).copy(),
                                   float(self.m.cam_fovy[mj_id]),depth.shape)
            data = None,depth,cam
        self.capture_ms.append(1000*(perf_counter()-start))
        return data


def same(a,b):
    if len(a)!=len(b):
        return False
    for left,right in zip(a,b,strict=True):
        for f in fields(left):
            x,y = getattr(left,f.name),getattr(right,f.name)
            if not np.array_equal(x,y):
                return False
    return True


def measure(t, renderer, model, seed, name, layout, kind, fast):
    t.depth_only = fast
    t.capture_ms = []
    start = perf_counter()
    cover = kind if kind in ("partial","hidden") else None
    items,sensor,observation_ms = trial.observe_sequence(t,renderer,layout,seed,model,cover)
    target,reason = policy.choose(items,name)
    elapsed = 1000*(perf_counter()-start)
    render_ms = sum(t.capture_ms[-4:])
    return items,sensor[1],dict(seed=seed,kind=kind,name=name,mode="depth" if fast else "rgb_depth",
                                status=reason,chosen=target.object_id if target else None,
                                active_capture_ms=render_ms,other_ms=observation_ms-render_ms,
                                observation_ms=observation_ms,setup_through_choice_ms=elapsed)


def main():
    t, model = TimedTable(),policy.load()
    rows, pairs = [], []
    with t.mj.Renderer(t.m,height=192,width=256) as renderer:
        for fast in (False,True):
            name,layout = trial.arrangement("normal",0,1079000)
            measure(t,renderer,model,1079000,name,layout,"normal",fast)
        for k,kind in enumerate(("normal","repeat","absent","unknown","partial","hidden")):
            for j in range(17):
                seed = 1070000+100*k+j
                name,layout = trial.arrangement(kind,j,seed)
                first = bool((17*k+j)%2)
                a,b = [measure(t,renderer,model,seed,name,layout,kind,fast) for fast in (first,not first)]
                equal = (same(a[0],b[0]) and np.array_equal(a[1],b[1])
                         and all(a[2][key]==b[2][key] for key in ("status","chosen")))
                pairs.append(equal)
                rows.extend([dict(r[2],matched=int(equal),order=i) for i,r in enumerate((a,b))])
            print(kind,sum(pairs),flush=True)
    h.write("observe_cost.csv",rows)
    result = dict(source=h.digest(Path(__file__)), observer=h.digest(Path(trial.__file__)),
                  csv=h.digest(h.OUT/"observe_cost.csv"), equal=sum(pairs), pairs=len(pairs))
    for mode in ("rgb_depth","depth"):
        result[mode] = {k:np.percentile([r[k] for r in rows if r["mode"]==mode],[50,95]).tolist()
                        for k in ("active_capture_ms","other_ms","observation_ms","setup_through_choice_ms")}
    result["passes"] = bool(all(pairs) and result["depth"]["observation_ms"][1]
                             <=.8*result["rgb_depth"]["observation_ms"][1])
    (h.OUT/"observe_cost.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
