"""Assemble private, offline 9r-c/d/e notebooks. GPU code is saved with --no-run only."""
import json
from copy import deepcopy
from pathlib import Path
import sys
from phase09_payload_notebook import create, ROOT


def prepare(base, out, job):
    gpu = job == "gpu"
    assert job in ("pilot", "gpu", "efficiency", "evaluate","dose")
    slug = {"gpu":"adapt-gpu","evaluate":"adapt-deploy","dose":"adapt-dose"}.get(job,"adapt-pilot")
    create(base, out, slug, "data")
    card = out / "kernel-metadata.json"
    meta = json.loads(card.read_text())
    path = out / meta["code_file"]
    book = json.loads(path.read_text())
    src = ["phase09-scene-check", "phase09-scale-gpu", "phase09-expert-validation",
           "phase09-expert-train-a", "phase09-expert-train-b", "phase07-act-gpu",
           "phase09-diffusion-epochs", "phase09-bc-hybrid", "phase09-full-video"]
    if not gpu:
        src.extend(["phase09-region-test", "phase09-stable-reach"])
    if job in ("evaluate","dose"):
        src.append("phase09-adapt-gpu")
    meta["kernel_sources"] = ["geekdele/so101-"+x for x in src]
    meta["enable_gpu"] = gpu
    assert meta["is_private"] and not meta["enable_internet"]
    cells = book["cells"]
    cells[0]["source"] = "# 9r 전이학습 · "+job+"\n기존 가중치는 읽기 전용. "+(
        "비공개 T4 두 장의 Draft에서 직접 실행한다. 종료 후 출력을 포함해 Quick Save한다."
        if gpu else "비공개 CPU 실행. 검증 시연과 신규 폐루프를 구분한다.")
    name = "phase09_adapt"
    modules = [name] + [name+"_"+suffix for suffix in {
        "pilot": ("roll",), "gpu": ("design","prefix","selection","gpu"),
        "efficiency": ("design","prefix","selection","probe","roll","factor","efficiency"),
        "dose": ("design","selection","eligibility","roll","dose"), "evaluate": ("roll",)}[job]]
    for module in modules:
        f = ROOT/"research"/(module+".py")
        cell = deepcopy(cells[-2])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+f.name+"\n"+f.read_text()
        cells.insert(-1,cell)
    command = {"pilot": [[name+".py"], [name+"_roll.py", "pilot"]],
               "gpu": [["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                         name+"_gpu.py"]],
               "efficiency": [[name+"_factor.py","fit"], [name+"_factor.py","pilot"],
                              [name+"_efficiency.py"]],
               "dose": [[name+"_dose.py","dose"]], "evaluate": [[name+"_roll.py", "evaluate"]]}[job]
    cells[-1]["source"] = "\n".join(
        f"subprocess.run([sys.executable, '-u', *{c!r}],cwd=work,check=True)" for c in command)
    if gpu:
        cells[-1]["source"] = ("import torch\nassert torch.cuda.device_count()==2 and "
            "all('T4' in torch.cuda.get_device_name(i) for i in range(2))\n"+cells[-1]["source"])
    path.write_text(json.dumps(book,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
