"""Render rank-zero progress in one notebook output, without widget extensions."""
import json
import subprocess
from time import monotonic

from tqdm import tqdm


def show_training(command, work):
    from IPython.display import display

    started = monotonic()
    panel = display({"text/plain": "T4 × 2 준비 중"}, raw=True, display_id=True)
    verified = 0
    name = ""
    details = ""
    with subprocess.Popen(command, cwd=work, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if not line.startswith("SO101_PROGRESS "):
                print(line, end="", flush=True)
                continue
            event = json.loads(line.split(" ", 1)[1])
            now = monotonic()
            if "total" in event:
                total, updates = event["total"], event["updates"]
                status = "데이터와 가중치 준비 중"
            elif "verified" in event:
                verified = event["verified"]
                status = "체크포인트 검증 완료"
            else:
                step = event["step"]
                if step == 0:
                    name, model_start, details = event["name"], now, ""
                status = "검증 및 저장 중" if step == updates else "학습 중"
                if "loss" in event:
                    details = (f"Step {step}   Loss {event['loss']:.6g}   "
                               f"Val RMSE {event['val_deg']:.4f}°   F1 {event['f1']:.3f}")

            lines = ["전체 검증  " + tqdm.format_meter(verified, total, now-started,
                                                        unit="model", ncols=72)]
            if name:
                lines += [f"{name}   {status}",
                          "현재 학습  " + tqdm.format_meter(step, updates, now-model_start,
                                                         unit="step", ncols=72)]
                if details:
                    lines.append(details)
            else:
                lines.append(status)
            if panel is not None:
                panel.update({"text/plain": "\n".join(lines)}, raw=True)
            elif "verified" in event or "loss" in event:
                print(*lines, sep="\n", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
