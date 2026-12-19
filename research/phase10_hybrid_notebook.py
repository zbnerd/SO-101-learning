"""Package one disjoint, pre-registered batch. Submission is a separate operation."""
import json
from pathlib import Path
import sys

from phase10_choice_notebook import build
from phase10_jaw_notebook import FILES
from phase10_hybrid_protocol import digest, frozen_gates, manifest, BASE, OLD


def package(base,out,job):
    files = [n for n in FILES if not n.startswith("phase10_reward")]
    files += ["phase10_routes.py","phase10_hybrid_protocol.py","phase10_hybrid_roll.py"]
    inputs = []
    extra = {}
    if job["jaw"]:
        inputs.append("geekdele/so101-phase10-jaw-development")
    if job["choice"]:
        inputs.append("geekdele/so101-phase10-choice-pilot")
    if job["gpu"]:
        from phase09_extend_notebook import plan
        extra["extend_plan.json"] = plan()
        inputs.append("geekdele/so101-phase09-extend-ddpm")
        files.append("phase09_extend_verify.py")
    command = "phase10_hybrid_roll.py"
    if job["label"]=="pilot":
        command = "phase10_hybrid_gate.py"
        files.append(command)
    build(base,out,"hybrid-"+job["label"],files,inputs,(command,))
    meta = json.loads((out/"kernel-metadata.json").read_text())
    path = out/meta["code_file"]
    nb = json.loads(path.read_text())
    cells = nb["cells"]
    if job["label"] in ("control","diffusion"):
        # Reproduce the original, unused class in the v1 reference notebooks.
        for cell in cells:
            if "class Hybrid(Choice, GatedJaw)" in cell["source"]:
                cell["source"] = cell["source"].replace(
                    "class Hybrid(Choice, GatedJaw)", "class Hybrid(Routes, Choice, GatedJaw)")
    for name,config in [("hybrid.json",job),*extra.items()]:
        cells.insert(-2,dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=
                            f"%%writefile /kaggle/temp/so101_full/{name}\n"+json.dumps(config)))
    path.write_text(json.dumps(nb,ensure_ascii=False))


def freeze_reference():
    return dict(prior=frozen_gates(), jobs=[manifest("control",BASE[:3],"test"),
                                            manifest("diffusion",BASE[3:],"test")])


if __name__=="__main__":
    folder = OLD/"phase10-hybrid-v1"
    pp = folder/(sys.argv[3]+"_freeze.json")
    if sys.argv[3]=="reference" and not pp.exists():
        pp.write_text(json.dumps(freeze_reference(),indent=2)+"\n")
    doc = json.loads(pp.read_text())
    assert doc["prior"]==frozen_gates()
    for job in doc["jobs"]:
        package(Path(sys.argv[1]),Path(sys.argv[2])/job["label"],job)
