"""Package the private CPU continuation without mounting any weights from an earlier pilot."""
import csv
import json
from copy import deepcopy
from pathlib import Path
import sys

from phase09_adapt_notebook import ROOT,prepare


def reference():
    folder = ROOT/"results/phase09-adapt-v1"
    def read(name):
        with (folder/name).open() as f:
            return list(csv.DictReader(f))
    def typed(k,v):
        if k in ("kind","mode","sha256"):
            return v
        return int(v) if k in ("copied","tensors","trainable","points","tp","fp","tn","fn") else float(v)
    lookup = {r["mode"]:{k:typed(k,v) for k,v in r.items()} for r in read("pilot.csv")
              if r["kind"]=="diffusion" and r["mode"] in ("full","scratch","mix")}
    hashes = {name:{r["seed"]:r["sha256"] for r in read(path) if r["policy"]=="diffusion_"+name[:-2]}
              for name,path in (("full_5","factor_trials.csv"),("mix_5","trials.csv"))}
    assert len(lookup)==3 and all(len(m)==6 for m in hashes.values())
    return dict(pilot=lookup,hashes=hashes,old_split=json.loads((folder/"pilot.json").read_text())["sim"]["split_sha256"])


def build(base,out,repeat=False,seeds=False):
    assert not (repeat and seeds)
    prepare(base,out,"pilot")
    meta = json.loads((out/"kernel-metadata.json").read_text())
    assert meta["id"]=="geekdele/so101-phase09-adapt-pilot"
    assert meta["is_private"] and not (meta["enable_gpu"] or meta["enable_internet"])
    file = out/meta["code_file"]
    book = json.loads(file.read_text())
    cells = book["cells"]
    cells[0]["source"] = "# 9r Diffusion 집게축 대조\n5개 및 17개 중첩 합성 시연. CPU 상에서 6개 개발 후 승인한 후보만 별도 24개 평가."
    sources = ["phase09_adapt_matched_gate.py","phase09_adapt_matched.py","matched_source.json"]
    if repeat:
        cells[0]["source"] = "# 9r 별도 5개 시연 재학습\n원본과 분리한 신규 학습 및 개발 후 동일한 24개 시험. v3 결과 미사용."
        sources.extend(("phase09_adapt_matched_replica.py","phase09_adapt_matched_repeat.py"))
    if seeds:
        cells[0]["source"] = "# 9r 학습 시드 반복\n47·53 시드, 5개 및 17개 시연. 기존 개발 6개에서만 확인한다."
        sources = ["phase09_adapt_matched_seeds.py"]
    for name in sources:
        cell = deepcopy(cells[-2])
        content = json.dumps(reference()) if name.endswith(".json") else (ROOT/"research"/name).read_text()
        cell["source"] = f"%%writefile /kaggle/temp/so101_full/{name}\n"+content
        cells.insert(-1,cell)
    entry = "phase09_adapt_matched_seeds.py" if seeds else (
        "phase09_adapt_matched_repeat.py" if repeat else "phase09_adapt_matched.py")
    cells[-1]["source"] = f"subprocess.run([sys.executable,'-u','{entry}'],cwd=work,check=True)"
    file.write_text(json.dumps(book,ensure_ascii=False))


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]),"--repeat" in sys.argv[3:],"--seeds" in sys.argv[3:])
