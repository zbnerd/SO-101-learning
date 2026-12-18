"""Prepare independent private CPU notebooks from the frozen 9p template."""
import argparse
import json
from pathlib import Path
from phase09_range_notebook import prepare, ROOT


def make(source, out, study="active-view"):
    prepare(source, out, "positions")
    path = out/"kernel-metadata.json"
    meta = json.loads(path.read_text())
    nbpath = out/meta["code_file"]
    nb = json.loads(nbpath.read_text())
    meta.update(id="geekdele/so101-phase09-active-view", title="SO101 Phase09 Active View",
                code_file="so101-phase09-active-view.ipynb")
    meta["kernel_sources"] = [k for k in meta["kernel_sources"] if not k.endswith(("scale-gpu","goal-bc"))]
    cells = nb["cells"]
    cells[0]["source"] = "# 9q · 목적지 관측, 로봇 가림과 별도 관측 자세\n카메라 비교 전용. 이동 및 학습 없음."
    for cell, name in zip(cells[-3:-1], ("phase09_active_layout.py", "phase09_active.py"), strict=True):
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+name+"\n"+(ROOT/"research"/name).read_text()
    cells[-1]["source"] = "subprocess.run([sys.executable,'-u','phase09_active.py'],cwd=work,check=True)"
    if study=="source-audit":
        meta.update(id="geekdele/so101-phase09-source-audit",title="SO101 Phase09 Source Audit",
                    code_file="so101-phase09-source-audit.ipynb")
        meta["kernel_sources"] = ["geekdele/so101-"+name for name in (
            "phase09-scene-check","phase09-scale-gpu","phase09-expert-validation",
            "phase07-act-gpu","phase09-diffusion-epochs","phase09-bc-hybrid")]
        cells[0]["source"] = "# 9r · 기존 두 출처의 동결 정책과 단위 대조\n검증 시연에 대한 CPU 추론 전용."
        del cells[-5:-2]
        cells[-2]["source"] = ("%%writefile /kaggle/temp/so101_full/phase09_source_audit.py\n"
                              +(ROOT/"research/phase09_source_audit.py").read_text())
        cells[-1]["source"] = "subprocess.run([sys.executable,'-u','phase09_source_audit.py'],cwd=work,check=True)"
    nbpath.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    path.write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("study",choices=("active-view","source-audit"))
    args = parser.parse_args()
    make(args.source,args.out,args.study)
