"""Kaggle CPU control experiment. Freeze Seed 11 commands across the v3 scenes."""
import json
from pathlib import Path
from time import perf_counter

import phase09_pick as pick

REFERENCE = "2899600d5f0686e339b92fcc5d6af5a08bfa35fb200a98e96ea85272e208250c"


def main():
    start = perf_counter()
    path, = pick.INPUT.rglob("scene_check.json")
    reference, = pick.INPUT.rglob("pick.json")
    assert pick.digest(path) == pick.replay.SCENE
    assert pick.digest(reference) == REFERENCE
    ref = json.loads(reference.read_text())
    assert pick.digest(Path(pick.__file__)) == ref["source_sha256"]
    # The later geometry revision adds an opt-in circular container only.
    assert pick.digest(Path(pick.obj.__file__)) in {
        ref["geometry_sha256"], "b9c6900afe3f4a87a8b2d38897eded4f12a8fd4a6cda488869b4f3d79c45030d"
    }
    root = path.with_name("sim_assets")
    for name, sha in json.loads(path.read_text())["files"].items():
        assert pick.digest(root / name) == sha
    mj, _ = pick.sim.runtime(root)
    model = pick.obj.build(mj, root)
    initial, plans = pick.layout(mj, model, 11)
    fixed, _ = pick.drive(plans)
    assert initial == ref["episodes"][0]["scene"]
    rows = []
    for episode in ref["episodes"]:
        scene = episode["scene"]
        scores, _ = pick.evaluate(mj, model, scene, fixed)
        if scene["seed"] == 11:
            for key in ("grasp", "placed", "success", "steps", "hand_contacts"):
                assert scores[key] == episode["scores"][key]
        rows.append(dict(seed=scene["seed"], scores=scores))
        print(scene["seed"], scores, flush=True)
    result = dict(reference_sha256=REFERENCE, source_sha256=pick.digest(Path(__file__)),
                  fixed_seed=11, mujoco=mj.__version__, fps=ref["fps"],
                  episodes=rows, seconds=perf_counter()-start)
    (pick.OUT / "fixed.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
