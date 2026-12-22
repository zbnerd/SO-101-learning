"""One updating display for both ranks. Keep the full diagnostic log on Kaggle."""
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from phase10_full_progress import status,gpu,SAVE

OUT=Path("/kaggle/working/rpl_whole_mix")


def run(work,cfg,hours=9.0):
    from IPython.display import display,clear_output
    if not 0<hours<=10:
        raise ValueError("세션 시간 범위를 확인하세요")
    until=time.time()+hours*3600
    env=dict(os.environ,RPL_UNTIL=str(until))
    OUT.mkdir(exist_ok=True,parents=True)
    state=work/"fit.json"
    state.unlink(missing_ok=True)
    screen=display({"text/plain":"입력과 재개 지점 확인 중"},raw=True,display_id=True)
    log=OUT/"train.log"
    cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc_per_node=2","phase10_whole_train.py"]
    last=0.
    with log.open("a") as stream, subprocess.Popen(cmd,cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT) as proc:
        while True:
            code=proc.poll()
            if time.time()-last>=5:
                devices=gpu()
                last=time.time()
            lines=status(work,cfg,True)
            lines[0]=lines[0].replace("2/2","전체 혼합")
            if state.exists():
                info=json.loads(state.read_text())
                lines.insert(3,f'실물 {info["real"]:,}/{cfg["real"]:,}   합성 {info["simulation"]:,}/{cfg["simulation"]:,}   FP32 재시도 {info["fp32_retries"]}')
            text="\n".join(lines+[devices,"설정한 세션 예산 잔여 "+str(timedelta(seconds=max(0,int(until-time.time()))))])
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
            f.seek(max(0,log.stat().st_size-8000))
            raise RuntimeError(str(log)+"\n"+f.read().decode(errors="replace"))
    result=json.loads((OUT/"progress.json").read_text())
    assert (OUT/result["path"]).is_file()
    if not result["completed"]:
        print("부분 저장 · "+SAVE+" 후 새 세션에서 이 버전의 Output을 Input으로 연결")
        return
    assert all((OUT/k).is_file() for k in ("best.pt","final.pt"))
    print("전체 혼합 Train 1 Epoch와 검증 완료 ·",OUT,"·",SAVE)
