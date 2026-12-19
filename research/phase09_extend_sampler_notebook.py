"""Private CPU sampler study with only read-only validation data and earlier checkpoints."""
import json
import sys
from pathlib import Path
from phase09_extend_notebook import ROOT, plan, prepare


def build(base,out):
    prepare(base,out,"dose")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    old = out/meta["code_file"]
    slug = "so101-phase09-extend-sampler"
    meta.update(id="geekdele/"+slug, title="SO101 Phase09 Extend Sampler",code_file=slug+".ipynb")
    meta["kernel_sources"] = ["geekdele/so101-phase09-"+s for s in
                              ("expert-validation","scale-gpu","adapt-progress","adapt-check")]
    assert meta["is_private"] and not meta["enable_gpu"] and not meta["enable_internet"]
    nb = json.loads(old.read_text())
    cells = nb["cells"]
    cells[0]["source"] = "# 9r-f · Validation 고정 관측의 샘플링 방법과 명령 청크\n기존 네 모델. 학습과 제어 없음."
    files = {"extend_plan.json":json.dumps(plan()),
             "phase09_extend_sampler.py":(ROOT/"research/phase09_extend_sampler.py").read_text()}
    for name, body in files.items():
        cells.insert(-2,dict(cell_type="code",metadata={},outputs=[],execution_count=None,
                             source=f"%%writefile /kaggle/temp/so101_full/{name}\n"+body))
    cells[-2]["source"] = "# 추론 진행률\n검증 시연 13개에서 모델 4개와 샘플러 4개를 비교한다."
    cells[-1]["source"] = ("subprocess.run([sys.executable,'-u','phase09_extend_sampler.py'],"
                            "cwd=work,check=True)")
    old.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
