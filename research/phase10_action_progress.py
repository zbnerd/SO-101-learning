"""Single updating panel for the four-task manual run."""
from datetime import timedelta
import os
from pathlib import Path
import json
import subprocess
import sys
import time
from phase10_rpl_progress import meter,gpu

SAVE="Save Version → Quick Save → Advanced Settings → Save Output"


def panel(d):
    elapsed=d["speed"]
    eta=str(timedelta(seconds=round((d["total"]-d["images"])/elapsed))) if elapsed else "계산 중"
    lines=[f'실물 명령 · Epoch 1/1 · {d["stage"]} · 남은 모델 {4 if d["stage"]!="완료" else 0} · ETA {eta}',
           "전체 "+meter(d["images"],d["total"]),
           "Train Step "+meter(d["cursors"][0],d["steps"][0]),
           "Validation Step "+meter(d["cursors"][1],d["steps"][1]),
           f'시연 {d["episodes"]:,}/{d["targets"]:,}   Train {d["train"]:,}   검증 {d["val"]:,}   {elapsed:.1f}창/s   저장 Step {d["saved"]}   LR {d["lr"]:.6g}']
    lines.append(f'동일 배치 FP32 재계산 {d.get("fp32_retries",0)}회')
    for i,key in enumerate(d["models"]):
        line=f'{key:12s} Loss {d["loss"][i]:.5f}   Train 평균 {d["average"][i]:.5f}'
        if d["val"]:
            line+=f'   검증 {d["val_loss"][i]:.5f}   첫 명령 MAE {d["mae"][i]:.4f}'
        lines.append(line)
    for i,r in enumerate(d["stats"]):
        lines.append(f'GPU {i}   {d["rank_samples"][i]:,}창   {r.get("rate",0):.1f}창/s   대기 {r.get("wait_s",0):.1f}s   연산 {r.get("compute_s",0):.1f}s')
    return lines


def run(work,hours=9.):
    from IPython.display import display,clear_output
    out=Path("/kaggle/working/rpl_actions_real")
    out.mkdir(exist_ok=True)
    log=out/"train.log"
    live=work/"actions-live.json"
    live.unlink(missing_ok=True)
    screen=display({"text/plain":"실물 입력과 분할 검증 중"},display_id=True,raw=True)
    cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc_per_node=2",
         "phase10_action_train.py"]
    until=time.time()+hours*3600
    last=0
    with log.open("a") as f,subprocess.Popen(cmd,cwd=work,env=dict(os.environ,RPL_UNTIL=str(until)),
                                             stdout=f,stderr=subprocess.STDOUT) as proc:
        while True:
            code=proc.poll()
            if time.time()-last>=5:
                devices=gpu()
                last=time.time()
            lines=panel(json.loads(live.read_text())) if live.exists() else ["시연·통계·저장본 확인 중"]
            text="\n".join(lines+[devices,"설정 예산 잔여 "+str(timedelta(seconds=max(0,int(until-time.time()))))])
            if screen is None:
                clear_output(wait=True)
                print(text,flush=True)
            else:
                screen.update({"text/plain":text},raw=True)
            if code is not None:
                break
            time.sleep(1)
    if code:
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-7000))
            raise RuntimeError(str(log)+"\n"+f.read().decode(errors="replace"))
    info=json.loads((out/"progress.json").read_text())
    assert (out/info["path"]).is_file()
    if info["completed"]:
        assert info["cursors"]==info["steps"] and all((out/(k+"-final.pt")).is_file() for k in info["models"])
    print("네 모델 완료" if info["completed"] else "부분 완료 · 저장한 Output을 새 세션에 연결",out,SAVE)
