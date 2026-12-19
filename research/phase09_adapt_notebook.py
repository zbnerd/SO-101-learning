"""Assemble private offline notebooks. The 40-model grid is for manual execution."""
import json
from copy import deepcopy
from pathlib import Path
import sys
from phase09_payload_notebook import create, ROOT


def prepare(base, out, job):
    copy_slug = {"gpu-progress":"adapt-progress","gpu-check":"adapt-check"}.get(job)
    check = job == "gpu-check"
    if copy_slug:
        job = "gpu"
    gpu = job == "gpu"
    assert job in ("pilot", "gpu", "efficiency", "evaluate","dose")
    slug = {"gpu":"adapt-gpu","evaluate":"adapt-deploy","dose":"adapt-dose"}.get(job,"adapt-pilot")
    if copy_slug:
        slug = copy_slug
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
        src.append("phase09-adapt-progress")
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
    if job == "dose":
        cells.insert(-1, dict(cell_type="markdown",metadata={},source=
            "# MuJoCo 평가 진행률\n작업자 3개가 각각 46회 실행한다. 학습 및 가중치 갱신은 없다."))
    if gpu:
        if check:
            cells[0]["source"] = ("# 9r 전이학습 · T4 두 장 실행 확인\n"
                "시연 17개와 시드 47에서 Diffusion의 무작위 초기화와 전체 미세조정을 비교한다. "
                "기존 40개 조건과 별도로 저장한다.")
            command[0].append("--check-pair")
        cells[0]["source"] += "\n\n실행 중에는 Table of contents에서 **학습 진행률**을 선택한다."
        helper = deepcopy(cells[-1])
        helper["source"] = (ROOT/"research"/"phase09_adapt_progress.py").read_text()
        heading = deepcopy(cells[0])
        heading["source"] = (
            "# 학습 진행률\n"
            "위 막대는 저장과 재검증을 마친 모델 수, 아래 막대는 현재 모델의 학습 단계다. "
            "대괄호 안은 경과 시간과 예상 잔여 시간이다. "
            f"완료되면 마지막 줄에 `Verified checkpoints {2 if check else 40}` 표시가 나온다.")
        cells[-1:-1] = [helper, heading]
        cells[-1]["source"] = ("import torch\nassert torch.cuda.device_count()==2 and "
            "all('T4' in torch.cuda.get_device_name(i) for i in range(2))\n"
            f"show_training([sys.executable, '-u', *{command[0]!r}], work)")
    path.write_text(json.dumps(book,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
