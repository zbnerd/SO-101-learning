"""Generate an offline private CPU notebook from the verified 9p template."""
import json
import sys
from pathlib import Path

from phase09_adapt_notebook import prepare, ROOT


def build(base, out, slug="choice-pilot", more=(), sources=(), command=("phase10_choice_roll.py",)):
    prepare(base,out,"dose")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    path = out/meta["code_file"]
    book = json.loads(path.read_text())
    stem = "so101-phase10-"+slug
    meta.update(id="geekdele/"+stem,title="SO101 Phase10 "+slug.replace("-"," ").title(),
                code_file=stem+".ipynb")
    meta["kernel_sources"].extend(sources)
    cells = book["cells"]
    cells[0]["source"] = "# SO-101 · "+slug+"\n비공개 CPU. 비교 후보마다 센서·안전 검사·독립 채점 조건을 유지한다."
    cells[-2]["source"] = "# MuJoCo 실행 기록\n시드와 종료 사유를 각 실행 직후 표시한다."
    for name in ("phase10_choice.py","phase10_choice_roll.py","phase10_reward.py","phase10_reward.json",*more):
        body = "%%writefile /kaggle/temp/so101_full/"+name+"\n"+(ROOT/"research"/name).read_text()
        cells.insert(-2,dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=body))
    cells[-1]["source"] = f"subprocess.run([sys.executable,'-u',*{command!r}],cwd=work,check=True)"
    assert meta["is_private"] and not any(meta[k] for k in ("enable_gpu","enable_internet"))
    path.rename(out/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
