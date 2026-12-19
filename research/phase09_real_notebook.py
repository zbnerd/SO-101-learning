"""Generate private, manual T4 × 2 notebooks. No execution or submission."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {"diffusion": "Diffusion", "act": "ACT", "bc": "BC"}
SLUG = "so101-phase09-real4367-"


def build(kind, base, shards=(1,)):
    name = NAMES[kind]
    slug = SLUG+kind
    source = [f"geekdele/so101-phase09-real-media-{i:02d}" for i in shards]
    target = base/(slug+"-v2")
    target.mkdir(parents=True, exist_ok=True)
    meta = dict(id="geekdele/"+slug, title="SO101 Phase09 Real4367 "+name, code_file=slug+".ipynb",
                language="python", kernel_type="notebook", is_private=True, enable_gpu=True,
                enable_internet=True, enable_tpu=False, machine_shape="NvidiaTeslaT4",
                dataset_sources=["geekdele/so101-bench-real-sample"], kernel_sources=source)
    cells = []

    def add(text, markdown=False):
        cell = dict(cell_type="markdown" if markdown else "code", metadata={}, source=text)
        if not markdown:
            cell.update(outputs=[], execution_count=None)
            if not text.startswith("%%"):
                compile(text, slug, "exec")
        cells.append(cell)

    add(f"""# 9r-g · 실물 4,367개 전체 사전학습 · {name}
**비공개 Kaggle에서 T4 × 2와 Internet을 확인하고 Run All을 누른 뒤 목차에서 학습 진행률로 이동하세요.**
직접 가져온 노트북에서도 입력 연결을 시도합니다. 자동 연결이 안 되면 Add Input에서
`geekdele/so101-bench-real-sample` 및 `geekdele/so101-phase09-real-media-01`의 출력을 연결하세요.
기존 분할을 모두 포함한 사전학습 전용 모델입니다. 기존 Validation과 Test는 독립 평가로 쓸 수 없습니다.
30 Hz의 2,465,943프레임을 한 번씩 사용합니다. 두 카메라를 96×128로 디코딩합니다.
공개 원본에서 필요한 영상만 읽습니다. 기존 Kaggle 입력과 연결된 real_media 출력을 우선 사용합니다.
관절 기록과 길이 또는 시간이 맞지 않는 카메라 구간은 마스킹하고 정상 관절·행동 기록을 유지합니다.
두 카메라 시각이 반 프레임 이상 다르고 원인을 가릴 수 없으면 양쪽 영상을 제외합니다.
제외 근거는 alignment.json, 사용량은 coverage.csv와 progress.json에 남깁니다. 파일 해시 오류는 실행을 중단합니다.
이력은 과거 8프레임, 전역 배치는 최대 256, 작업 지시는 1,081개 ID의 임베딩으로 조건화합니다.
기본 1 epoch은 처리량 60~180 학습 프레임/초 가정 시 약 3.8~11.4시간입니다. 실측 ETA에는 준비 시간도 반영됩니다.

## 저장과 재개
약 8천 프레임마다 가중치와 옵티마이저, 난수, 다음 에피소드 위치를 저장합니다.
기본 세션은 9.5시간이 지나면 현재 블록을 마치고 종료합니다. 실제 제한에 맞게 아래 SESSION_HOURS를 조정하세요.
종료 후 **Save Version → Quick Save → Advanced Settings → Save Output**으로 저장하세요.
이어 학습할 때는 저장한 출력을 새 비공개 Draft의 **Add Input**으로 연결하고 Run All을 누르세요.
동일 세션에서는 같은 작업 폴더에서 자동 재개합니다. 이전 저장본을 연결하지 않고 새 세션을 열면 처음부터 시작합니다.
전체 완료는 마지막 Verified와 coverage.csv, progress.json의 수치를 확인하세요.""", True)
    add(f'''from pathlib import Path
import os, sys, shutil
EPOCHS = 1
SESSION_HOURS = 9.5
KIND = "{kind}"
work = Path("/kaggle/temp/real4367_code") / KIND
inputs = Path("/kaggle/input")
assert inputs.is_dir() and Path("/kaggle/working").is_dir(), "Run only on Kaggle"
work.mkdir(exist_ok=True, parents=True)
assert shutil.which("ffmpeg"), "FFmpeg required"
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")
print(KIND, "· T4 × 2 ·", EPOCHS, "epoch · 2,465,943 frames/epoch")
if not any(inputs.rglob("so101_bench_sample")):
    import kagglehub
    print("기존 데이터셋 연결 중")
    kagglehub.dataset_download("geekdele/so101-bench-real-sample")
if not any(inputs.rglob("media_01.json")):
    import kagglehub
    print("기존 누락 영상 묶음 1 연결 중")
    kagglehub.notebook_output_download("geekdele/so101-phase09-real-media-01/versions/1")
root, = [p for p in inputs.rglob("so101_bench_sample") if (p/"meta/info.json").exists()]
os.environ["REAL4367_ROOT"] = str(root)
assert any(inputs.rglob("media_01.json")), "Add Input → geekdele/so101-phase09-real-media-01"
print(root, "· 영상 묶음 1 확인")''')
    add("## 입력 처리와 모델 코드\n각 파일은 임시 디렉터리에 작성합니다. 훈련은 마지막 셀에서 시작합니다.", True)
    for file in ["media.json", "media.py", "stream.py", "models.py", "train.py"]:
        p = HERE/("phase09_real_"+file)
        text = p.read_text()
        if file.endswith(".py"):
            compile(text, str(p), "exec")
        add(f"%%writefile /kaggle/temp/real4367_code/{kind}/{p.name}\n"+text)
    add((HERE/"phase09_real_progress.py").read_text())
    add("""# 학습 진행률
전체 학습 막대 아래에서 에피소드 수와 두 영상이 모두 들어간 프레임 수를 확인하세요.
상단 및 손목의 다운로드·디코딩 막대는 해당 파일을 준비하는 동안 표시됩니다.
Loss는 현재 블록의 두 GPU 평균입니다. 에폭별 평균은 progress.json에 저장합니다.
에폭이 끝나기 전에 세션이 종료되면 체크포인트를 저장하고 이어서 학습하세요.""", True)
    add('''show_training([sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
               "--nproc_per_node=2", "phase09_real_train.py", KIND,
               "--epochs", str(EPOCHS), "--hours", str(SESSION_HOURS)], work)''')
    notebook = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3",
                    display_name="Python 3", language="python")), nbformat=4, nbformat_minor=4)
    (target/meta["code_file"]).write_text(json.dumps(notebook, ensure_ascii=False))
    (target/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=NAMES)
    parser.add_argument("--base", type=Path, default=HERE.parent/"experiments")
    parser.add_argument("--shards", nargs="*", type=int, choices=range(1, 5), default=[1])
    args = parser.parse_args()
    build(args.kind, args.base, args.shards)
