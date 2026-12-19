"""v3 of the same private residual study. Keep the PPO weight and gate exact."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from phase10_residual_verify_notebook import prepare, ROOT


def build(base,out):
    reference = ROOT/"results/phase10-residual-v1"
    prepare(base,out,reference)
    metadata = json.loads((out/"kernel-metadata.json").read_text())
    notebook = out/metadata["code_file"]
    nb = json.loads(notebook.read_text())
    cells = nb["cells"]
    # The first version references 144 hashes only. No PPO test scene or label is mounted.
    old = json.loads(cells[-2]["source"].split("\n",1)[1])
    v2 = (reference/"v2_residual_gate.json").read_bytes()
    receipt = json.loads(v2)
    manifest = json.loads((reference/"v2_run.json").read_text())
    old["receipt"] = sha256(v2).hexdigest()
    assert json.dumps(receipt,indent=2).encode()==v2
    assert old["receipt"]==manifest["outputs"]["residual_gate.json"]
    assert receipt["eligible"]=="R" and receipt["weights_sha256"]==old["weights_sha256"]
    cells[0]["source"] = "# Phase 10d · 동결 PPO를 보존하고 같은 하강과 조임 구간에서 잔차 SAC 비교"
    sources = dict(zip(("residual_v1.json","v2_receipt.json","phase10_residual_sac.py"),
        (json.dumps(old,indent=2),v2.decode(),(ROOT/"research/phase10_residual_sac.py").read_text())))
    for c,(name,text) in zip(cells[-4:-1],sources.items()):
        c["source"] = "%%writefile /kaggle/temp/so101_full/"+name+"\n"+text
    cells[-1]["source"] = cells[-1]["source"].replace("'phase10_residual_recheck.py'",
                                                    "'phase10_residual_sac.py'")
    notebook.write_text(json.dumps(nb,ensure_ascii=False))


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
