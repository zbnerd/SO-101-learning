"""9y-j. Reuse measured HOME depths. Instrument evidence only, without an actuator."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

CASES = ("intact","single_pixel","id_switch","stale","dropped_frame","reverse_time","move_6mm",
         "hidden_occupancy","wrong_bin","duplicate_target","low_confidence","lost_front","occluded",
         "uncertain_geometry","unrecognized_object","misassociated_position")


def perturb(name,items,destination):
    objects=deepcopy(items)
    target=next(a for a in objects if a.class_name=="block")
    dest=next(a for a in objects if a.class_name==destination)
    tick=1/30
    orphan=0
    if name=="single_pixel":
        orphan=1
    elif name=="id_switch":
        target.object_id,dest.object_id=dest.object_id,target.object_id
    elif name=="stale":
        tick=.25
    elif name=="dropped_frame":
        objects=[]
    elif name=="reverse_time":
        tick=-1/30
    elif name=="move_6mm":
        target.position=target.position+[.006,0,0]
    elif name=="hidden_occupancy":
        orphan=32
    elif name=="wrong_bin":
        dest.class_name="round_bin" if destination=="square_bin" else "square_bin"
    elif name in ("duplicate_target","unrecognized_object"):
        other=deepcopy(target)
        other.object_id=max(x.object_id for x in objects)+1
        if name=="unrecognized_object":
            other.class_name="unknown"
        objects.append(other)
    elif name=="low_confidence":
        target.confidence=.74
    elif name=="lost_front":
        target.confirmed=False
    elif name=="occluded":
        target.status="occluded"
    elif name=="uncertain_geometry":
        dest.uncertainty_mm=None
    elif name=="misassociated_position":
        dest.position,target.position=target.position,dest.position
    elif name!="intact":
        raise ValueError(name)
    return objects,tick,orphan


def verify(seed, path, model):
    from phase09_reobserve import detect,policy
    from phase09_instances import Camera
    from phase09_pitch_yworld import Scene
    state=policy.Tracker()
    with np.load(path,allow_pickle=False) as f:
        addresses=dict(zip(f["keys"].tolist(),f["ids"].tolist(),strict=True))
        def lookup(key):
            return f[f"a{addresses[key]}"]
        for frame in range(3):
            data,refs={},{}
            for cam in ("top","front"):
                prefix=f"{frame}/{cam}/"
                z=lookup(prefix+"depth")
                c=lookup(prefix+"camera")
                data[cam]=(z,Camera(c[:3],c[3:12].reshape(3,3),c[-1],z.shape))
                refs[cam]=lookup(prefix+"blank")
            objects,orphans=detect(data,refs,model)
            current=state.update(objects)
            expected=[k for k in addresses if k.startswith(f"track/{frame}/") and k.endswith("/state")]
            assert len(expected)==len(current)
            for obj in current:
                base=f"track/{frame}/{obj.object_id}/"
                np.testing.assert_array_equal(obj.mask,lookup(base+"mask"))
                np.testing.assert_allclose(np.r_[obj.class_id,obj.confidence,obj.streak,obj.confirmed,
                          obj.position,obj.dimensions],lookup(base+"state")[:10],rtol=0,atol=1e-7)
                assert lookup(base+"status").item()==obj.status
        assert int(lookup("2/top/orphan").sum())==orphans
    bins=[o.class_name for o in current if o.class_name in ("round_bin","square_bin")]
    dest=bins[0] if len(bins)==1 else "unresolved"
    first=Scene()
    first.update(current,dest,0.,orphans)
    eligible=first.ready(0.,1)
    info=dict(seed=seed,verified=1,n=len(current),orphan=orphans,eligible=int(eligible),
              rejected="|".join(sorted(first.hazards)),issued=0)
    rows=[]
    if eligible:
        for name in CASES:
            sample=deepcopy(first)
            items,stamp,n=perturb(name,current,dest)
            sample.update(items,dest,stamp,n)
            response=sample.ready(stamp,2)
            sample.update(current,dest,max(0,stamp)+1/30)
            again=sample.ready(sample.stamp,3)
            rows.append(dict(seed=seed,case=name,ready=int(response),next_ready=int(again),
                        danger=int(name!="intact" and (response or again)),issued=0,
                        hazards="|".join(sorted(sample.hazards))))
    return info,rows


def main():
    from phase09_hover import INPUT, OUT, write
    from phase09_reobserve import policy
    folder,=INPUT.rglob("y_sensor")
    spec=Path("allocation.json")
    config=json.loads(spec.read_bytes())
    assert config["check"]==sha256(Path(__file__).read_bytes()).hexdigest()
    model=policy.load()
    scenes,rows=[],[]
    for key,expected in config["inputs"].items():
        path=folder/f"{key}.npz"
        assert sha256(path.read_bytes()).hexdigest()==expected
        info,events=verify(key,path,model)
        scenes.append(info)
        rows.extend(events)
        if len(scenes)%20==0:
            print("Restored",len(scenes),len(rows),flush=True)
    assert rows
    write("restored.csv",scenes)
    write("challenges.csv",rows)
    (OUT/"runtime.json").write_text(json.dumps(dict(job="y-check", dispatch=False, numpy=np.__version__,
            allocation=sha256(spec.read_bytes()).hexdigest(),cases=CASES,model=policy.DEPTH_SHA)))


if __name__=="__main__":
    main()
