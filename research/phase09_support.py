"""Second, independent contact study. Change collision resolution, not the task criteria."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import phase09_stability as baseline
from phase09_stability import NAMES, h, scene

MODES = ("original","multi","firm","multi_firm","multi_roll","multi_firm_roll")


def configure(t, mode):
    """Reset all changes between paired runs. Only the two free cylinders receive local changes."""
    assert mode in MODES
    m = t.m
    bit = int(t.mj.mjtEnableBit.mjENBL_MULTICCD)
    m.opt.enableflags = (int(m.opt.enableflags) & ~bit) | (bit if "multi" in mode else 0)
    table = m.geom("table").id
    for name in NAMES:
        idx, = t.geoms[name]
        # At priority 1 preserve the default mixed coefficients except for the time constant.
        np.testing.assert_allclose(m.geom_solimp[idx],m.geom_solimp[table])
        m.geom_priority[idx] = int("firm" in mode)
        m.geom_solref[idx,0] = .005 if "firm" in mode else .02
        m.geom_friction[idx,:] = np.maximum([.9,.004,.0001],m.geom_friction[table])
        baseline.material(t, name, "rolling_1mm" if "roll" in mode else "original")


def group(t,split,mode,curves):
    configure(t,mode)
    material = "rolling_1mm" if "roll" in mode else "original"
    rows = []
    start = len(curves)
    count, offset = (10,1030000) if split=="validation" else (20,1040000)
    for i,name in enumerate(NAMES):
        for j in range(count):
            row = baseline.trial(t,name,material,split,offset+100*i+j,curves)
            row["mode"] = mode
            rows.append(row)
    for r in curves[start:]:
        r["mode"] = mode
    print(split, mode, sum(r["passed"] for r in rows),
          max(r["peak_mm"] for r in rows),np.mean([r["contacts_mean"] for r in rows]),flush=True)
    return rows


def main():
    start = perf_counter()
    manifest, = h.INPUT.rglob("stability.json")
    prior = json.loads(manifest.read_text())
    assert prior["source"]==h.digest(Path(baseline.__file__)) and not prior["confirmed"]
    t = scene.Table()
    before = t.m.geom_solref[t.geoms["pen"][0]].copy()
    np.testing.assert_allclose(before,[.02,1])
    assert t.m.geom_priority[t.m.geom("table").id]==0
    rows, curves = [], []
    for mode in MODES:
        rows.extend(group(t,"validation",mode,curves))
    locked = next((m for m in MODES if all(r["passed"] for r in rows if r["mode"]==m)),None)
    print("locked",locked,flush=True)
    for mode in dict.fromkeys(("original",locked)):
        if mode is not None:
            rows.extend(group(t,"test",mode,curves))
    confirmed = [name for name in NAMES if locked and sum(r["passed"] for r in rows if
                 r["name"]==name and r["split"]=="test" and r["mode"]==locked)==20]
    h.write("support.csv",rows)
    h.write("support_onset.csv",curves)
    result = dict(choice=locked, confirmed=confirmed, source=h.digest(Path(__file__)), previous=h.digest(manifest),
                  csv=h.digest(h.OUT/"support.csv"), elapsed=perf_counter()-start)
    (h.OUT/"support.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
