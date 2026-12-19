"""Prepare the offline 9r-f notebook. The owner alone runs the T4 x2 draft."""
import csv
import json
from pathlib import Path
import sys
from phase09_adapt_notebook import ROOT, prepare

DATA = ROOT/"results/phase09-adapt-v1"
STEM = "so101-phase09-extend-ddpm"


def plan():
    grid, pair, splits = [json.loads((DATA/name).read_text()) for name in
                          ("grid.json", "gpu_pair.json", "prefix.json")]
    assert grid["sources"]["diffusion"] == pair["sources"]["diffusion"]
    assert grid["updates"] == pair["updates"] == 800 and grid["batch"] == pair["batch"] == 128
    with (DATA/"grid_scores.csv").open() as f:
        scores = [r for r in csv.DictReader(f) if r["kind"] == "diffusion"]
    sizes = ("17", "50", "100")
    digests = {s:splits["split"][s]["split_sha256"] for s in sizes}
    reuse = {}
    for filename, records in [("adapt_gpu.json", scores), ("adapt_pair.json", pair["runs"])]:
        assert len(records) == 2 and all(r["split"] == digests["17"] for r in records)
        reuse[filename] = {r["name"]:r["sha256"] for r in records}
    known = {name for rec in reuse.values() for name in rec}
    tasks = [dict(mode=m, size=int(s), seed=seed, order_seed=seed, name=f"diffusion_{m}_{s}_{seed}")
             for s in sizes for seed in (43,47,53) for m in ("scratch","full")]
    new = [job for job in tasks if job["name"] not in known]
    assert len(new) == 14
    return dict(source=grid["sources"]["diffusion"]["sha256"], splits=digests, reuse=reuse, new=new)


def build(base, out):
    prepare(base, out, "gpu-progress")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    old = out/meta["code_file"]
    nb = json.loads(old.read_text())
    meta.update(id="geekdele/"+STEM, title="SO101 Phase09 Extend DDPM", code_file=STEM+".ipynb")
    meta["kernel_sources"] += ["geekdele/so101-phase09-adapt-"+k for k in ("progress","check")]
    assert meta["is_private"] and not meta["enable_internet"] and meta["enable_gpu"]
    cells = nb["cells"]
    cells[0]["source"] = """# 9r-f · Diffusion 시연 규모와 실물 전이
비공개 T4 × 2 Draft에서 Run All을 누르고 Table of contents → **학습 진행률**로 이동하세요.
A0 무작위 초기화와 A2 실물 모델 전체 미세조정을 17·50·100개 시연, 시드 43·47·53으로 비교합니다.
시연 17개의 시드 43·47은 기존 4개 체크포인트를 검증해 재사용합니다. 새 14개는 모델당 800회,
전역 배치 128로 갱신합니다. 기존 실행 기준 준비 시간을 포함해 약 14~18분 예상합니다.
Validation은 13개 에피소드로 고정합니다. Test와 물리 실행은 이 노트북에서 하지 않습니다.

100단계마다 두 GPU의 RNG, 모델, 옵티마이저와 곡선을 /kaggle/working/extend 에 보관합니다.
실행 중단 후 이 폴더가 남아 있으면 Run All로 재개할 수 있습니다. 세션을 삭제하면 저장하지 않은 파일이 사라집니다.
검증 완료 후 Save Version → Quick Save → Advanced Settings → Save Output으로 출력을 저장하세요."""
    files = {"phase09_extend_gpu.py":(ROOT/"research/phase09_extend_gpu.py").read_text(),
             "extend_plan.json":json.dumps(plan(), indent=2)}
    cells[-3:-3] = [dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                         source=f"%%writefile /kaggle/temp/so101_full/{name}\n"+body)
                    for name, body in files.items()]
    cells[-3]["source"] = (ROOT/"research/phase09_extend_progress.py").read_text()
    cells[-2]["source"] = """# 학습 진행률
첫 막대는 신규 모델 수, 둘째는 현재 모델의 Step입니다. 대괄호의 < 뒤는 예상 잔여 시간입니다.
Validation Loss는 100회마다 고정 잡음과 16시점 간격으로 기록합니다. 최종 RMSE는 전체 검증셋으로 계산합니다.
마지막 줄에서 `Verified checkpoints 18 (14 new + 4 reused)`를 확인하세요."""
    cells[-1]["source"] = cells[-1]["source"].replace("phase09_adapt_gpu.py", "phase09_extend_gpu.py")
    assert "phase09_extend_gpu.py" in cells[-1]["source"]
    old.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False))
    card.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
