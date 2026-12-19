"""One private Kaggle CPU notebook per disjoint evaluation batch."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from phase09_adapt_notebook import prepare, ROOT


def build(base, out, batch):
    path = ROOT/"results/phase09-adapt-v1/grid_freeze.json"
    plan = json.loads(path.read_text())
    seeds = plan["batches"][batch]
    assert plan["eligible"] and seeds
    prepare(base, out, "dose")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    original = out/meta["code_file"]
    slug = "so101-phase09-adapt-exam-"+batch
    meta.update(id="geekdele/"+slug, title="SO101 Phase09 Adapt Exam "+batch.upper(),
                code_file=slug+".ipynb")
    book = json.loads(original.read_text())
    cells = book["cells"]
    for source in (path, ROOT/"research/phase09_adapt_exam.py"):
        cell = deepcopy(cells[-1])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+source.name+"\n"+source.read_text()
        cells.insert(-2,cell)
    count = len(seeds)*(1+len(plan["eligible"]))
    cells[-2]["source"] = (f"# MuJoCo 독립 평가 진행률\n{seeds[0]}~{seeds[-1]} 배치, 총 {count}회. "
                           "개발 단계에서 고정한 제어 권한과 체크포인트만 사용한다.")
    cells[-1]["source"] = ("subprocess.run([sys.executable, '-u', 'phase09_adapt_exam.py', "
                            f"'dose', '{batch}'],cwd=work,check=True)")
    (out/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))
    original.unlink()


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
