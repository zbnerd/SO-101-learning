"""Build a private CPU notebook. Never submit or modify a previous version here."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from phase09_payload_notebook import create, ROOT


def build(base, out):
    create(base,out,"residual","eval","payload-ridge")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    path = out/meta["code_file"]
    nb = json.loads(path.read_text())
    name = "so101-phase10-residual"
    meta.update(id="geekdele/"+name,title="SO101 Phase10 Residual",code_file=name+".ipynb")
    cells = nb["cells"]
    cells[0]["source"] = "# Phase 10d·f · 제한된 연속 PPO와 하강·폐쇄 비교, 안전 정지 및 복구 검증"
    for filename in ("phase10_residual_spec.py","phase10_residual.py","phase10_residual_run.py",
                     "phase10_reward.py","phase10_reward.json"):
        cell = deepcopy(cells[-2])
        cell["source"] = ("%%writefile /kaggle/temp/so101_full/"+filename+"\n"
                          +(ROOT/"research"/filename).read_text())
        cells.insert(-1,cell)
    cells[-1]["source"] = ("import os\nfor k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',"
        "'LP_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'\n"
        "subprocess.run([sys.executable,'-u','phase10_residual_run.py'],cwd=work,check=True)")
    path.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
