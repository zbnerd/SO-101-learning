"""CPU validation only after the user saves the verified 9r-f GPU outputs."""
import json
from pathlib import Path
import sys
from phase09_extend_notebook import ROOT, STEM, plan, prepare
from phase09_extend_verify import DEV, CANDIDATES


def build(base, out, receipt):
    doc = json.loads(receipt.read_text())
    assert doc["version"].rsplit("/",1)[0] == "geekdele/"+STEM
    assert doc["verified"] == 18 and len(doc["card"]) == 64
    prepare(base,out,"dose")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    path = out/meta["code_file"]
    slug = "so101-phase09-extend-jaw"
    meta.update(id="geekdele/"+slug, title="SO101 Phase09 Extend Jaw",code_file=slug+".ipynb")
    meta["kernel_sources"] = ["geekdele/so101-phase09-"+s for s in
            ("scene-check","region-test","stable-reach","adapt-progress","adapt-check","extend-ddpm")]
    assert meta["is_private"] and not meta["enable_internet"] and not meta["enable_gpu"]
    book = json.loads(path.read_text())
    cells = book["cells"]
    cells[0]["source"] = "# 9r-f · 집게 폐쇄축 검증\n비공개 CPU, 신규 좁은 개발 배치 6개."
    files = {"extend_plan.json":json.dumps(plan()),"extend_gpu.sha256":doc["card"]}
    for name in ("phase09_extend_verify.py","phase09_extend_dev.py"):
        files[name] = (ROOT/"research"/name).read_text()
    for name, body in files.items():
        cells.insert(-2,dict(cell_type="code",metadata={},outputs=[],execution_count=None,
                             source=f"%%writefile /kaggle/temp/so101_full/{name}\n"+body))
    cells[-2]["source"] = (f"# MuJoCo 검증 진행률\n{DEV[0]}~{DEV[-1]}, "
                            f"기준선과 6개 후보, 총 {len(DEV)*(1+len(CANDIDATES))}회.")
    cells[-1]["source"] = ("subprocess.run([sys.executable,'-u','phase09_extend_dev.py','dose'],"
                            "cwd=work,check=True)")
    path.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    build(*map(Path,sys.argv[1:]))
