"""Assemble private development on top of the original 9r grid inputs."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from phase09_adapt_notebook import ROOT, prepare

FILES = ("phase10_residual_spec.py","phase10_residual.py","phase10_residual_run.py",
         "phase10_residual_sac.py","phase10_reward.py","phase10_reward.json",
         "phase10_jaw_spec.py","phase10_jaw.py")


def build(base,out):
    prepare(base,out,"dose")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    original = out/meta["code_file"]
    slug = "so101-phase10-jaw-development"
    meta.pop("id_no",None)
    meta.update(id="geekdele/"+slug,title="SO101 Phase10 Jaw Development",code_file=slug+".ipynb")
    assert meta["is_private"] and not meta["enable_internet"] and not meta["enable_gpu"]
    book = json.loads(original.read_text())
    cells = book["cells"]
    cells[0]["source"] = "# 10i · Diffusion 집게 명령에 제한된 PPO·SAC 잔차를 더하는 CPU 개발 시험"
    for filename in (*FILES,"phase10_jaw_run.py"):
        cell = deepcopy(cells[-1])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+filename+"\n"+(ROOT/"research"/filename).read_text()
        cells.insert(-2,cell)
    cells[-2]["source"] = ("# 학습 및 검증 진행률\n인양 유지까지 각 작업자 12회, 독립 개발 검증은 "
                           "6개 장면 × 7개 후보, 고장 대조 2개 × 잔차 4개. 위험 사건이 있으면 해당 후보를 차단한다.")
    cells[-1]["source"] = ("import os\nfor key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',"
        "'LP_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'\n"
        "subprocess.run([sys.executable,'-u','phase10_jaw_run.py'],cwd=work,check=True)")
    (out/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))
    original.unlink()


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
