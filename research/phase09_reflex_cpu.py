"""9r-i–m private CPU-only notebooks assembled from the immutable pair benchmark."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from phase09_pair_cpu import build, ROOT

OUT=ROOT/"results/phase09-reflex-v1"
PAIR=ROOT/"results/phase09-pair-v1"
FIG=ROOT/"figures/phase09/reflex"


def notebook(base,folder,job,program,files=(),kernels=(),datasets=()):
    build(base,folder,"dev")
    path=folder/"kernel-metadata.json"
    meta=json.loads(path.read_text())
    old=folder/meta["code_file"]
    book=json.loads(old.read_text())
    cells=book["cells"]
    slug="so101-reflex-"+job
    meta.update(id="geekdele/"+slug,title="SO101 Reflex "+job.title(),code_file=slug+".ipynb",
                kernel_sources=meta["kernel_sources"]+list(kernels),dataset_sources=list(datasets))
    assert meta["is_private"] and not any(meta[k] for k in ("enable_gpu","enable_tpu","enable_internet"))
    for f in (PAIR/"weights.json",*files,ROOT/"research"/(program+".py")):
        cells.insert(-2,dict(cell_type="code",metadata={},execution_count=None,outputs=[],
                             source="%%writefile /kaggle/temp/so101_full/"+f.name+"\n"+f.read_text()))
    cells[0]["source"]="# 9r-i~m 동결 추론 · "+job+"\n비공개 CPU 분석과 모의 센서 진단. 기존 제어 기준 및 가중치를 유지한다."
    cells[-1]["source"]=f"subprocess.run([sys.executable,'-u','{program}.py','{job}'],cwd=work,check=True)"
    (folder/meta["code_file"]).write_text(json.dumps(book,ensure_ascii=False))
    path.write_text(json.dumps(meta,indent=2))
    old.unlink()


if __name__=="__main__":
    base,folder,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    if job=="seeds":
        notebook(base,folder,job,"phase09_reflex_noise",kernels=["geekdele/so101-reflex-contact/1"])
    elif job=="joints":
        notebook(base,folder,job,"phase09_reflex_real",files=[ROOT/"research"/n for n in ("phase09_real_media.py","phase09_real_media.json","phase09_real_stream.py")],kernels=["geekdele/so101-phase09-full-video"],datasets=["geekdele/so101-bench-real-sample"])
    elif job=="plant":
        notebook(base,folder,job,"phase09_reflex_physics",files=[ROOT/"research"/("phase09_reflex_"+s+".py") for s in ("sense","control")],kernels=["geekdele/so101-reflex-contact/1"])
    elif job=="contact":
        notebook(base,folder,job,"phase09_reflex_sense")
    else:
        files=[ROOT/"research"/("phase09_reflex_"+s+".py") for s in ("sense","control","noise")]
        if job not in ("slow","drive","chunk","random","repeat"):
            study=OUT/job/"study.json"
            plan=json.loads(study.read_text())
            assert job in plan["jobs"] and plan["protocol"]==sha256((OUT/"protocol.json").read_bytes()).hexdigest()
            if job=="joint" or job.startswith("final-"):
                for f in files+[ROOT/"research"/"phase09_reflex_roll.py"]:
                    assert sha256(f.read_bytes()).hexdigest()==plan["source"][f.stem.split("_")[-1]]
            if job.startswith("final-"):
                assert plan==json.loads((OUT/"freeze.json").read_text())
                assert all(plan["selection"][k]["accepted"] for k in plan["labels"])
            files.append(study)
        notebook(base,folder,job,"phase09_reflex_roll",files=files)
