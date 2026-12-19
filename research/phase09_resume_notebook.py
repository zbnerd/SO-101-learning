"""Build manual T4 x2 continuation or its read-only CPU cache dependency."""
import argparse
import json
from pathlib import Path

from phase09_resume_state import sha, V2

ROOT = Path(__file__).resolve().parent
PREFIX = "so101-phase09-real4367-"
ORIGINAL = "geekdele/"+PREFIX+"diffusion"
MEDIA = "geekdele/so101-phase09-real-media-01"
CACHE = "geekdele/"+PREFIX+"next"


def build(base, cpu=False):
    slug = PREFIX+("next" if cpu else "resume")
    target = Path(base)/(slug+("-v1" if cpu else "-v2"))
    target.mkdir(parents=True, exist_ok=True)
    meta = dict(id="geekdele/"+slug, title="SO101 Phase09 Real4367 "+("Next" if cpu else "Resume"),
                code_file=slug+".ipynb", language="python", kernel_type="notebook",
                is_private=True, enable_gpu=not cpu, enable_internet=True, enable_tpu=False,
                dataset_sources=["geekdele/so101-bench-real-sample"], kernel_sources=[MEDIA, ORIGINAL])
    cells = []

    def add(text, markdown=False):
        cell = dict(cell_type="markdown" if markdown else "code", metadata={}, source=text)
        if not markdown:
            cell.update(outputs=[], execution_count=None)
            if not text.startswith("%%"):
                compile(text, slug, "exec")
        cells.append(cell)

    files = ["real_media.json", "real_media.py", "real_stream.py", "real_models.py"]
    if cpu:
        add("# 9r-g 재개 준비\nCPU에서 저장본을 읽고 다음 입력 영상만 채워 둔다. 학습은 하지 않는다.", True)
        folder = "/kaggle/working"
        files.append("resume_cache.py")
    else:
        meta["machine_shape"] = "NvidiaTeslaT4"
        meta["kernel_sources"].append(CACHE)
        folder = "/kaggle/temp/real4367_code/resume"
        files.extend(["real_train.py", "real_progress.py", "resume_state.py", "resume_feed.py",
                      "resume_train.py", "resume_progress.py"])
        add("""# Diffusion · 실물 4,367개 · Quick Save v2 이어 학습
**T4 × 2와 Internet을 확인하고 Run All을 누른 뒤 목차의 학습 진행률로 이동하세요.**
원본 Step 2,913의 733,728프레임과 1,004개 에피소드를 이어받습니다.
다음 업데이트는 2,914입니다. 1,732,215프레임은 203 frame/s 가정 시 약 2시간 22분이 걸립니다.
네트워크와 디코딩에 따라 달라집니다. 처음부터 학습하는 경로는 없습니다.
기존 분할 전체를 사용하므로 이후 평가는 새 독립 데이터로 진행합니다.

## 저장
완료 또는 중단 후 **Save Version → Quick Save → Advanced Settings → Save Output**을 선택하세요.
출력은 `/kaggle/working/real_diffusion_continue`에 남습니다.
다음 세션에서는 원본 v2 입력을 유지하고 이번 출력도 Add Input으로 연결하세요.
새 체크포인트가 있으면 가장 최근에 저장이 끝난 블록부터 자동으로 이어갑니다.""", True)
        add(f'''from pathlib import Path
import os, sys, shutil
SESSION_HOURS = 9.5
inputs = Path("/kaggle/input")
work = Path("{folder}")
assert inputs.exists() and shutil.which("ffmpeg"), "Kaggle with FFmpeg required"
work.mkdir(parents=True, exist_ok=True)
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")
if not any(inputs.rglob("so101_bench_sample")):
    import kagglehub
    kagglehub.dataset_download("geekdele/so101-bench-real-sample")
root, = [p for p in inputs.rglob("so101_bench_sample") if (p/"meta/info.json").is_file()]
os.environ["REAL4367_ROOT"] = str(root)
for name, source in [("real4367_diffusion_resume.pt", "{ORIGINAL}/versions/2"),
                     ("media_01.json", "{MEDIA}/versions/1"),
                     ("media_02.json", "{CACHE}/versions/1")]:
    if not any(inputs.rglob(name)):
        import kagglehub
        print("입력 연결 중", source, flush=True)
        kagglehub.notebook_output_download(source)
    if not any(inputs.rglob(name)):
        raise FileNotFoundError(f"{{name}} 누락 · Add Input → {{source}} · 신규 학습 금지")
print("입력 연결 확인", root)''')
        add("## 입력과 학습 코드\n기존 모델과 데이터 변환을 그대로 로드하고 이어 학습 전용 실행부를 사용합니다.", True)

    for suffix in files:
        path = ROOT/("phase09_"+suffix)
        if path.name in V2 and sha(path) != V2[path.name]:
            raise ValueError(f"Unexpected v2 code {path}")
        text = path.read_text()
        if path.suffix == ".py":
            compile(text, path.name, "exec")
        add(f"%%writefile {folder}/{path.name}\n"+text)
    if cpu:
        add("from phase09_resume_cache import inspect\ninspect()")
    else:
        add("""# 학습 진행률
두 GPU의 이번 세션 샘플 수가 함께 증가하는지 확인하세요. 누적값에는 이전 배치 분배로 계산한 값도 포함됩니다.
평균 Loss는 이전 체크포인트부터 누적한 프레임 기준입니다. 에피소드 수는 블록 완료 시 갱신합니다.
Fwd와 Bwd는 현재 블록의 업데이트당 평균입니다. NCCL 표시는 최근 통계 동기화와 CPU 결과 수신 시간입니다.
백그라운드 영상 준비는 GPU와 동시에 진행됩니다. 마지막 Verified가 최종 파일 재로딩 확인입니다.""", True)
        add('''sys.path.insert(0, str(work))
from phase09_resume_progress import show_resume
show_resume([sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
             "--nproc_per_node=2", "phase09_resume_train.py", str(SESSION_HOURS)], work)''')
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3",
              language="python")), nbformat=4, nbformat_minor=4)
    (target/meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False))
    (target/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--base", type=Path, default=ROOT.parent/"experiments")
    args = parser.parse_args()
    print(build(args.base, args.cache))
