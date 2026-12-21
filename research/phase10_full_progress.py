"""One display for labeling, training, validation and resumable safe stops."""
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from phase10_rpl_progress import meter,gpu

OUT=Path("/kaggle/working/rpl_full_real")
SAVE="Save Version → Quick Save → Advanced Settings → Save Output"


def eta(left,speed):
    return str(timedelta(seconds=round(left/speed))) if speed else "계산 중"


def status(work,cfg,fit):
    if not fit:
        files=[work/f"label-{r}.json" for r in (0,1)]
        rows=[json.loads(p.read_text()) if p.exists() else {} for p in files]
        def total(k):
            return sum(r.get(k,0) for r in rows)
        n=sum(cfg["counts"])
        return [f'1/2 · 자동 라벨 · 학습 구성 1개 대기 · 남은 라벨 시간 {eta(n-total("images"),total("speed"))}',
                "영상 "+meter(total("images"),n),"저장 블록 "+meter(total("blocks"),289),
                f'시연 {total("episodes"):,} · 통과 {total("accepted"):,} · 총 {total("speed"):.1f}장/s',
                *[f'GPU {i}   {r.get("images",0):,}장   {r.get("speed",0):.1f}장/s' for i,r in enumerate(rows)]]
    p=work/"fit.json"
    if not p.exists():
        return ["2/2 · 체크포인트와 블록 검증 · 학습 구성 1개"]
    s=json.loads(p.read_text())
    v=s["validation"]
    parts="   ".join(f"{k} {x:.4f}" for k,x in zip(("box","mask","cls","dfl"),s["parts"]))
    return [f'2/2 · {s["stage"]}   Epoch 1/1   남은 구성 {int(s["stage"]!="완료")}   ETA {eta(s["remaining"],s["speed"])}',
            "학습·검증 "+meter(s["images"]+v["images"],s["train"]+s["val_n"]),
            "Step "+meter(s["step"],s["steps"]),
            f'시연 {s["episodes"]:,}/{s["targets"]:,}   Train {s["images"]:,}/{s["train"]:,}   {s["speed"]:.1f}장/s   저장 Step {s["saved"]}',
            f'Loss {s["loss"]:.5f}   평균 {s["mean"]:.5f}   LR {s["lr"]:.5g}   '+parts,
            f'검증 {v["images"]:,}/{s["val_n"]:,}   Loss {v["loss"]:.5f}   약한 라벨 적중률 {v["hit50"]:.1%}   평균 IoU {v["mean_iou"]:.3f}' if v["images"] else "검증 대기",
            *[f'GPU {i}   {s["rank_samples"][i]:,}장   학습 {r.get("train_sps",0):.1f}장/s   입력 대기 {r.get("wait_s",0):.1f}s   연산 {r.get("compute_s",0):.1f}s'
              for i,r in enumerate(s["metrics"])]]


def run(work,cfg,hours):
    from IPython.display import display,clear_output
    if not 0<hours<=10:
        raise ValueError("세션 예산을 확인하세요")
    until=time.time()+hours*3600
    env=dict(os.environ,RPL_UNTIL=str(until))
    OUT.mkdir(exist_ok=True,parents=True)
    for name in ("fit","label-0","label-1"):
        (work/(name+".json")).unlink(missing_ok=True)
    screen=display({"text/plain":"입력 준비 중"},raw=True,display_id=True)
    last=0.
    devices=""
    for fit,phase in enumerate(("label","train")):
        log=OUT/(phase+".log")
        cmd=[sys.executable,"-u","-m","torch.distributed.run","--standalone","--nproc_per_node=2",
             "phase10_full_"+phase+".py"]
        with log.open("a") as stream, subprocess.Popen(cmd,cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT) as proc:
            while True:
                code=proc.poll()
                if time.time()-last>=5:
                    devices=gpu()
                    last=time.time()
                lines=status(work,cfg,fit)
                text="\n".join(lines+[devices,"설정한 세션 예산 잔여 "+str(timedelta(seconds=max(0,int(until-time.time()))))])
                if screen is None:
                    clear_output(wait=True)
                    print(text)
                else:
                    screen.update({"text/plain":text},raw=True)
                if code is not None:
                    break
                time.sleep(1)
        if code:
            with log.open("rb") as f:
                f.seek(max(0,log.stat().st_size-7000))
                raise RuntimeError(str(log)+"\n"+f.read().decode(errors="replace"))
        if not fit:
            if len(list((OUT/"labels").glob("pseudo-*.json")))!=289 or time.time()>=until:
                print("라벨 단계 부분 저장 · "+SAVE+" 후 새 세션 Input으로 연결")
                return
        else:
            result=json.loads((OUT/"progress.json").read_text())
            if not result["completed"]:
                print("학습·검증 부분 저장 · "+SAVE+" 후 새 세션 Input으로 연결")
                return
            assert all((OUT/k).is_file() for k in ("inventory.json","best.pt","final.pt",result["path"]))
            print("실물 Train 1 Epoch와 검증 완료 ·",OUT,"·",SAVE)
