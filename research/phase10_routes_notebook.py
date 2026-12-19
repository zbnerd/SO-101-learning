"""Package the private CPU experiment from the archived goal-viewer v1."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from phase09_payload_notebook import ROOT, create


def build(source, out):
    create(source,out,"routes","geometry")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    old = out/meta["code_file"]
    nb = json.loads(old.read_text())
    stem = "so101-phase10-routes"
    meta.update(id="geekdele/"+stem,title="SO101 Phase10 Routes",code_file=stem+".ipynb")
    assert meta["is_private"] and not any(meta[k] for k in ("enable_gpu","enable_internet","enable_tpu"))
    cells = nb["cells"]
    cells[0]["source"] = ("# 10k 사각 통 하강의 형상 및 경로 대조\n"
        "사각 통 계획 거부 6건 및 신규 개발 6개에 통 두 형상, 기존 E와 대체 위치 검사를 적용한다. "
        "안전 여유와 정식 30초 판정은 유지한다. 마지막 셀에서 3개 워커별 진행 수를 출력한다.")
    for name in ("phase10_routes","phase10_routes_paths","phase10_routes_roll"):
        f = ROOT/"research"/(name+".py")
        cell = deepcopy(cells[-2])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+f.name+"\n"+f.read_text()
        cells.insert(-1,cell)
    cells[-1]["source"] = "subprocess.run([sys.executable,'-u','phase10_routes_roll.py'],cwd=work,check=True)"
    old.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
