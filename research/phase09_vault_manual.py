"""Package user-run notebooks. Never include Kaggle credentials or upload grants."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import zlib

import phase09_vault_notebook as jobs

DATA = [
    ("so101_bench_sample/meta/info.json", jobs.SAMPLE),
    (jobs.AV1.split("/")[1]+"-writes.json", jobs.AV1+"-writes"),
]
SAVED = [("real_diffusion/real4367_diffusion_resume.pt", jobs.SAVED[0]+"/versions/2"),
         ("real_diffusion_continue/real4367_diffusion_resume.pt", jobs.SAVED[1]+"/versions/4")]
NOTEBOOKS = [(f"real_media/media_{i:02d}.json", handle+"/versions/1")
             for i,handle in enumerate(jobs.EARLY+jobs.RAW, 1)] + SAVED


def markdown(text):
    return dict(cell_type="markdown",metadata={},source=text)


def code(text):
    return dict(cell_type="code",metadata={},source=text,execution_count=None,outputs=[])


def load(folder):
    p = next(folder.glob("*.ipynb"))
    return json.loads(p.read_text())


def standalone(cells, *, gpu=False):
    """Make a single cold-start entry point, including the exact pinned source bytes."""
    sources, steps = {}, []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        if src.startswith("%%writefile "):
            header, _, body = src.partition("\n")
            name = Path(header).name
            if name in sources or not name.startswith("phase09_"):
                raise ValueError(name)
            sources[name] = body
        else:
            steps.append(src)
    if not sources or len(steps) < 2:
        raise ValueError("Expected input setup, embedded modules and a run command")
    raw = json.dumps(sources, sort_keys=True, ensure_ascii=False).encode()
    packed = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    bootstrap = f'''# SO-101 소스와 원본 파일 목록을 이 셀에 압축해 보관합니다.
# 다른 셀의 실행 이력이나 /kaggle/working의 이전 파일은 사용하지 않습니다.
import base64, hashlib, importlib.util, json, tempfile, zlib
_payload = {packed!r}
_raw = zlib.decompress(base64.b64decode(_payload, validate=True))
if hashlib.sha256(_raw).hexdigest() != {hashlib.sha256(raw).hexdigest()!r}:
    raise ValueError("내장 코드 검증 실패 · 원본 노트북을 다시 가져오세요.")
_sources = json.loads(_raw)
_code_dir = Path(tempfile.mkdtemp(prefix="so101_", dir="/kaggle/temp"))
for _name, _source in _sources.items():
    if Path(_name).name != _name or not _name.startswith("phase09_"):
        raise ValueError(_name)
    _file = _code_dir / _name
    _file.write_bytes(_source.encode())
    if _file.read_bytes() != _source.encode():
        raise OSError(f"파일 복원 실패 · {{_name}}")
    if _file.suffix == ".py":
        sys.modules.pop(_file.stem, None)
sys.path.insert(0, str(_code_dir))
importlib.invalidate_caches()
for _name in _sources:
    if _name.endswith(".py"):
        _spec = importlib.util.find_spec(Path(_name).stem)
        if _spec is None or Path(_spec.origin) != _code_dir / _name:
            raise ImportError(f"내장 모듈 경로 확인 실패 · {{_name}}")
print(f"내장 파일 {{len(_sources)}}개 검증 완료 · {{_code_dir}}", flush=True)'''
    if gpu:
        bootstrap += "\nwork = _code_dir"
    return code("\n\n".join([steps[0], bootstrap, *steps[1:]]))


def emit(nb, path, *, internet=False, gpu=False):
    nb["metadata"]["kaggle"] = dict(isInternetEnabled=internet, isGpuEnabled=gpu,
                                    language="python", sourceType="notebook", dataSources=[])
    for cell in nb["cells"]:
        source = cell["source"]
        if cell["cell_type"] == "code" and not source.startswith("%%"):
            compile(source, path.name, "exec")
        cell["source"] = source.splitlines(keepends=True)
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+"\n")
    print(path)


def first(folder):
    nb = load(jobs.upload_raw())
    cells = nb["cells"]
    cells[0] = markdown("""# 01 · 원본 290개 확보와 저장본 검사
**Private · Accelerator None · Internet On**. 원본을 확보하는 CPU 전용 작업입니다. GPU 학습은 하지 않습니다.
기존 영상 155개를 재사용하고 나머지 135개만 요청합니다. 기존 파일도 무결성을 대조하고 함께 비공개 저장용으로 전송합니다.

1. geekdele 계정에서 비공개 노트북으로 가져옵니다. Run All을 누르고 목차에서 **원본 영상 진행률**로 이동하세요.
2. 자동 연결이 안 되면 아래에서 안내하는 항목만 Add Input으로 연결하세요. 체크포인트는 원본 v2와 재개 v4가 필요합니다.
3. `Complete 290 290`과 `Read-only checkpoint audit`을 확인한 뒤 **Save Version → Quick Save → Advanced Settings → Save Output**을 선택하세요.
4. 결과를 저장하고 노트북 주소를 공유하면 소유자 측에서 영수증을 대조하고 원본 Dataset을 확정할 수 있습니다.
   `PARTIAL`이 표시되어도 출력을 보존하세요. 다른 세션에서는 앞서 저장한 receipt.json을 Add Input으로 연결합니다.

전송 영수증은 `/kaggle/working/receipt.json`에, 체크포인트 확인값은 `/kaggle/working/anchor.json`에 남습니다.
전송이 끝났어도 원본 Dataset이 등록되기 전에는 02를 시작하지 마세요.""")
    cells[1:1] = [markdown("## 입력 연결"), code(f'''import os, sys
from pathlib import Path
import kagglehub
from tqdm.auto import tqdm
inputs = Path("/kaggle/input")
assert inputs.is_dir(), "Kaggle CPU에서 실행하세요."
os.chdir("/kaggle/working")
sys.path.insert(0, os.getcwd())
datasets = {DATA!r}
notebooks = {NOTEBOOKS!r}
missing = []
for marker,handle in tqdm(datasets+notebooks, desc="입력 확인"):
    if not any(inputs.rglob(marker)):
        try:
            if (marker,handle) in datasets:
                kagglehub.dataset_download(handle)
            else:
                kagglehub.notebook_output_download(handle)
        except Exception as exc:
            print("자동 연결 실패", handle, type(exc).__name__)
    if not any(inputs.rglob(marker)):
        missing.append(handle)
if missing:
    raise FileNotFoundError("Add Input으로 연결한 뒤 다시 실행하세요. " + ", ".join(missing))
info, = inputs.rglob("so101_bench_sample/meta/info.json")
os.environ["REAL4367_ROOT"] = str(info.parents[1])
print("원본 입력, 전송 대상과 영상 3개 묶음, 저장본 v2 및 v4 연결 완료")'''),
                  markdown("## 원본 처리와 복원 코드")]
    cells.insert(-1,markdown("# 원본 영상 진행률\n기존 파일과 누락 파일 모두 크기 및 SHA-256 대조를 거칩니다. 전송 완료량 기준으로 ETA를 표시합니다."))
    emit(nb,folder/"01_SO101_Raw_CPU.ipynb",internet=True)


def second(folder, part, lo, hi, *, repair_manifest=None):
    nb = load(jobs.preprocess(lo, hi))
    cells = nb["cells"]
    cells[0] = markdown(f"""# 02 · CPU 전처리 {part:02d}/{len(jobs.PARTS):02d} · 블록 {lo}~{hi-1}
**Private · Accelerator None · Internet Off**. 01의 비공개 원본 Dataset이 등록된 후 시작하세요.
각 구간은 **서로 다른 새 노트북**에서 한 번씩 실행합니다. 순서는 무관합니다.

1. Add Input에서 `{jobs.SAMPLE}`, `{jobs.AV1}` 두 가지를 연결하세요.
2. 새 구간은 **Save Version → Save & Run All**로 한 번 실행하세요. 직접 Run All을 이미 눌렀다면
   목차 **전처리 진행률**에서 완료를 확인하고 Quick Save → Advanced Settings → **Save Output**으로 저장하세요.
3. `VERIFIED interval {lo} {hi} requested stop {hi}`와 저장된 Output의 RGB 파일 {hi-lo}개, 목록, 첫 구간의 timeline.npz를 확인하세요.
4. 공간 부족으로 일찍 멈추면 현재 Output도 보존하세요. 같은 파일을 새 노트북에 가져와
   START_BLOCK을 출력된 다음 블록 번호로 바꿔 이어갑니다. 원래 구간과 나머지 구간의 Output을 모두 03에 연결하세요.

각 프레임은 상단과 손목의 96×128 RGB uint8 두 장입니다. 두 카메라의 PTS와 관절 시각을 대조하고
기존 오류 마스크를 유지합니다. 무손실 압축 해제 후 픽셀 SHA-256을 대조합니다.
블록 0이 있는 첫 구간만 timeline.npz와 저장 형식 비교 결과를 만듭니다.
결과 경로는 `/kaggle/working/rgb4367/`입니다.""")
    cells.insert(1, code(f'''import os, sys, shutil
from pathlib import Path
START_BLOCK, STOP_BLOCK = {lo}, {hi}
if not {lo} <= START_BLOCK < STOP_BLOCK <= {hi}:
    raise ValueError("배정된 블록 범위를 확인하세요.")
os.chdir("/kaggle/working")
Path("/kaggle/temp").mkdir(exist_ok=True)
inputs = Path("/kaggle/input")
def unique(marker, handle):
    paths = list(inputs.rglob(marker))
    if len(paths) != 1:
        raise FileNotFoundError(f"Add Input에 {{handle}} 한 개가 필요합니다. 발견한 파일 수 {{len(paths)}}")
    return paths[0]
sample = unique("so101_bench_sample/meta/info.json", "{jobs.SAMPLE}").parents[1]
video = unique("videos/observation.images.wrist/chunk-000/file-020.mp4", "{jobs.AV1}")
os.environ["REAL4367_ROOT"] = str(sample)
os.environ["SO101_AV1_ROOT"] = str(video.parents[3])
if not shutil.which("ffmpeg"):
    raise RuntimeError("Kaggle CPU 이미지의 ffmpeg가 필요합니다.")
if any(Path("rgb4367").glob("rgb-*")):
    raise FileExistsError("기존 출력이 있습니다. 저장 후 새 노트북에서 남은 구간만 실행하세요.")
print("입력 확인 완료", sample, video.parents[3], "블록", START_BLOCK, "부터", STOP_BLOCK-1, "까지")'''))
    heading = markdown(f"""# 02 · 전처리 진행률 · {part:02d}/{len(jobs.PARTS):02d}
아래 코드 셀 하나로 입력 검사, 내장 소스 복원, 검증, 전처리를 순서대로 진행합니다.
이 노트북에서 검증한 블록과 프레임만 집계합니다. 첫 블록이 저장되면 구간 ETA가 나옵니다.
상단과 손목의 막대는 각각 현재 영상 한 파일의 디코딩 상태입니다. 다음 파일을 읽을 때 새로 시작합니다.""")
    cells[-1] = code(f'''import json
from phase09_vault_preprocess import build, OUT
build(START_BLOCK, STOP_BLOCK, "02 · 전처리 {part:02d}/{len(jobs.PARTS):02d}")
summary = json.loads((OUT/f"rgb-part-{{START_BLOCK:03d}}.json").read_text())
print("프레임", sum(b["frames"] for b in summary["blocks"]), "파일", len(summary["files"]))
if summary["complete"] and summary["stop"] == STOP_BLOCK:
    print("구간 완료 · 이 노트북의 Output을 저장하세요.")
else:
    print("부분 저장 · 다음 START_BLOCK =", summary["stop"], "· 나머지 구간이 필요합니다.")''')
    name = f"02_SO101_Preprocess_CPU_{part:02d}.ipynb"
    if repair_manifest is not None:
        raw = repair_manifest.read_bytes()
        ref = json.loads(raw)
        if (ref["start"] != lo or ref["stop"] != hi or not ref["complete"] or
                [x["index"] for x in ref["blocks"]] != list(range(lo, hi))):
            raise ValueError("Need a full reference for this interval")
        # Include only timing-independent checks, never links or binary data.
        pin = {k:ref[k] for k in ("start", "stop", "format", "revision", "files")}
        pin["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        pin["blocks"] = [{k:b[k] for k in ("index","episodes","frames","rgb_sha256","issues")}
                         for b in ref["blocks"]]
        cells.insert(-1, code("%%writefile /kaggle/working/phase09_repair.json\n"+
                              json.dumps(pin, sort_keys=True)))
        name = f"02_SO101_Repair_CPU_{part:02d}.ipynb"
        cells[0] = markdown(f"""# 02 · 전처리 {part:02d} 복구 · 블록 {lo}~{hi-1}
**Private · Accelerator None · Internet Off**. 원본 Dataset 두 개와 해당 구간의 기존 Output을 연결합니다.
새 노트북에서 **Save Version → Save & Run All** 한 번으로 실행하고 저장합니다.
이미 실행한 세션이 있다면 중복 실행하지 마세요.

기존 Output에서 목록과 SHA-256이 일치하는 블록은 복사합니다. 누락되거나 손상된 블록은 원본에서 복원합니다.
저장본이 마운트되지 않으면 이 구간 전체를 복원합니다. 복원 픽셀과 오류 마스크를 첫 실행과 비교합니다.
완료 후 Output에서 `rgb4367/`의 파일을 확인합니다. 03에는 이 구간의 복구본만 한 번 연결하세요.""")
        cells[-1] = code(f'''from phase09_vault_preprocess import build, OUT
reference = json.loads((_code_dir/"phase09_repair.json").read_text())
build(START_BLOCK, STOP_BLOCK, "02 · 복구 {part:02d}", repair=reference)
summary = json.loads((OUT/f"rgb-part-{{START_BLOCK:03d}}.json").read_text())
print("재사용", summary["repair"]["reused"], "복원", summary["repair"]["rebuilt"])
if not summary["complete"] or summary["stop"] != STOP_BLOCK or set(summary["files"]) != set(reference["files"]):
    raise RuntimeError("복구가 덜 끝났습니다. 이 출력을 03에 연결하지 마세요.")
print("복구 검증 완료", len(summary["blocks"]), "블록", sum(b["frames"] for b in summary["blocks"]), "프레임")''')
    nb["cells"] = [cells[0], heading, standalone(cells)]
    emit(nb, folder/name)


def third(folder, *, contract=None):
    nb = load(jobs.gpu(None, manual=True))
    cells = nb["cells"]
    cells[0] = markdown("""# 03 · Diffusion 이어 학습
**Private · Accelerator T4 × 2 · Internet Off**. 02 전체가 완료된 뒤에만 GPU를 켜세요.
Add Input에서 아래 저장 결과를 연결하세요.

- 02 전처리의 모든 Output을 각각 한 번씩 연결합니다. 통합 RGB Dataset을 쓰는 경우 그 하나만 연결합니다.
- `geekdele/so101-phase09-real4367-diffusion` **v2**, `geekdele/so101-phase09-real4367-resume` **v4**를 모두 연결합니다.
- 01 v1에서 확인한 체크포인트 SHA-256을 내장했습니다. 01 출력은 추가로 연결할 필요가 없습니다.
- 이 노트북을 다시 이어갈 때는 직전 03의 저장된 Output도 추가하세요.

Run All 후 목차 **학습 진행률**에서 확인하세요. 289개 블록과 프레임 범위, 저장본을 먼저 검증하고
사용 직전에 블록별 압축 파일과 복원 픽셀의 해시를 대조합니다. 입력이 부족하면 학습을 중단합니다.
원본 MP4와 별도 관절 Dataset을 연결할 필요가 없습니다.

"""+cells[0]["source"].split("\n", 1)[1]+"""

## 재개 기준
최초 재개 시 `Resume Step 3316`, `Next Step 3317`, `Restored Frames 835181`을 확인하세요.
목표는 누적 9,793 Step과 2,465,943프레임입니다. 기본 세션 예산은 9.5시간이며 블록마다 체크포인트를 갱신합니다.
두 GPU에서 혼합 정밀도로 학습하고 전역 배치 상한은 256입니다. 마지막 `Verified` 출력까지 확인하세요.""")
    if contract is not None:
        # Compare the exact six saved outputs before spawning any torchrun process.
        cells.insert(-1, code(f'''expected = {contract!r}
if json.loads((work/"vault-contract.json").read_text()) != expected:
    raise ValueError("현재 입력이 검증된 6개 전처리 결과와 다릅니다. 1구간은 Repair 01 v2를 연결하세요.")'''))
        cells[0]["source"] = cells[0]["source"].replace(
            "Add Input에서 아래 저장 결과를 연결하세요.",
            "입력 8개를 연결한 비공개 저장본입니다. 중복 추가하지 마세요.\n"
            "1구간은 Repair 01 v2, 나머지는 Part 02~06 v2를 사용합니다.")
    nb["cells"] = [c for c in cells if c["cell_type"] == "markdown"] + [standalone(cells, gpu=True)]
    emit(nb, folder/"03_SO101_Diffusion_GPU_3317.ipynb", gpu=True)


def offline(folder):
    """Prepare a private T4 x2 draft with the exact validated CPU and checkpoint versions."""
    data = jobs.HERE.parent/"results/phase09-vault-v1"
    stats = json.loads((data/"benchmark.json").read_text())
    contract = json.loads((data/"contract.json").read_text())
    if (contract["checkpoint"] != json.loads((data/"anchor.json").read_text())["sha256"]
            or contract["frames"] != 2465943 or len(contract["index"]) != 7):
        raise ValueError("Incomplete offline input contract")
    sources = []
    for i, (lo, hi) in enumerate(jobs.PARTS, 1):
        row = stats["repair_v2" if i == 1 else f"part{i:02d}_v2"]
        if (row["status"] != "COMPLETE" or (row["start"],row["stop_exclusive"]) != (lo,hi)
                or row["size_matches_http_content_range"] != hi-lo+int(lo == 0)
                or row["manifest_sha256"] != contract["index"][f"rgb-part-{lo:03d}.json"]):
            raise ValueError(f"Unverified cache part {i}")
        sources.append(f"{row['kernel']}/{row['version']}")
    sources.extend([jobs.SAVED[0]+"/2", jobs.SAVED[1]+"/4"])
    folder.mkdir(parents=True, exist_ok=True)
    third(folder, contract=contract)
    meta = dict(id="geekdele/so101-diffusion-4367-offline", title="SO101 Diffusion 4367 Offline",
                code_file="03_SO101_Diffusion_GPU_3317.ipynb", language="python", kernel_type="notebook",
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                machine_shape="NvidiaTeslaT4", dataset_sources=[], kernel_sources=sources)
    (folder/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")


def build(folder, *, keep_raw=False):
    folder.mkdir(parents=True, exist_ok=True)
    if keep_raw and not (folder/"01_SO101_Raw_CPU.ipynb").is_file():
        raise FileNotFoundError("01 notebook missing in handoff folder")
    original = jobs.BASE
    try:
        with TemporaryDirectory() as tmp:
            jobs.BASE = Path(tmp)
            if not keep_raw:
                first(folder)
            for i,(lo,hi) in enumerate(jobs.PARTS, 1):
                second(folder,i,lo,hi)
            third(folder)
    finally:
        jobs.BASE = original
    guide = folder/"README_KO.txt"
    guide.write_text(f"""SO-101 4,367 에피소드 · Kaggle 비공개 수동 실행
ZIP은 보관용입니다. SO101_3316 폴더에 이미 풀려 있는 .ipynb를 하나씩 선택하세요.
지금 열 파일은 01_SO101_Raw_CPU.ipynb입니다.

파일마다 아래 절차를 반복합니다.
1. https://www.kaggle.com/code/new → File → Import Notebook → 해당 .ipynb 한 개를 선택합니다.
2. 노트북을 Private으로 두고 파일명과 같은 이름을 붙이면 저장 결과를 찾기 쉽습니다.
3. 아래 단계에 맞게 Accelerator, Internet, Add Input을 설정합니다. 새 02 CPU 구간은 Save Version → Save & Run All로 한 번 실행하세요.
4. 01, 03 또는 이미 직접 Run All을 누른 구간은 Save Version → Quick Save → Advanced Settings → Save Output 켜기 → Save.
5. 저장된 버전의 실제 Output 파일 수와 범위를 확인한 뒤 세션을 닫습니다. 같은 구간에 두 실행 방식을 연달아 사용하지 마세요.
5. 저장한 버전의 Output 탭에서 아래 결과 파일을 확인한 뒤 세션을 종료합니다.
   출력이 없다면 세션을 유지하고 Save Output을 확인하세요. 학습이나 다운로드를 다시 실행하지 마세요.

01  CPU · Internet On
기존 155개를 재사용하고 135개를 추가 확보합니다. 입력 자동 연결이 실패하면 아래 목록에서 누락된 입력만 Add Input으로 추가합니다.
"""+ "".join(f"  {handle}\n" for marker,handle in DATA+NOTEBOOKS)+f"""
목차의 원본 영상 진행률에서 Complete 290 290과 Read-only checkpoint audit을 확인합니다.
저장할 출력은 receipt.json, anchor.json입니다. 감사 실패 메시지가 나오면 보이는 출력과 오류를 함께 보존하세요.
저장한 비공개 노트북 주소를 Codex에 알려주세요. receipt.json을 대조하고 {jobs.AV1} 등록을 마쳐야 02를 실행할 수 있습니다.
PARTIAL이면 Output도 저장합니다. 다음 실행에서는 이전 receipt.json을 연결하세요.

02  CPU · Internet Off
Add Input에 {jobs.SAMPLE} 및 {jobs.AV1}을 연결합니다.
02_SO101_Preprocess_CPU_01.ipynb부터 _06.ipynb까지 각기 다른 새 노트북에서 실행합니다.
각 Output의 rgb4367 폴더에 .bin, rgb-part-*.json이 있고 첫 구간에는 timeline.npz도 있어야 합니다.
목차의 전처리 진행률에서 구간별 처리량, 상단·손목 디코딩, 저장량과 ETA를 확인하세요.
아래 완료 문구와 실제 저장한 구간 끝 번호가 같은지 확인하세요.
"""+ "".join(f"  {i:02d}  VERIFIED interval {lo} {hi} requested stop {hi}\n"
               for i,(lo,hi) in enumerate(jobs.PARTS,1))+f"""
공간이 부족하면 나온 구간을 저장하고 새 노트북에서 START_BLOCK을 안내된 번호로 바꿔 나머지를 완료하세요.

03  GPU · T4 × 2 · Internet Off
03_SO101_Diffusion_GPU_3317.ipynb를 가져오세요. 전처리 완료와 입력 연결을 확인한 뒤 GPU를 켜세요.
모든 02 출력과 {jobs.SAVED[0]} v2, {jobs.SAVED[1]} v4를 Add Input으로 연결합니다.
01 출력의 체크포인트 SHA-256이 내장되어 있습니다. 후속 재개 시 직전 03 Output도 연결하세요.
목차에서 캐시 검증 진행률 → GPU 학습 진행률을 선택합니다. 최초 재개는 Step 3316 → 3317입니다.
프레임과 Step은 누적값이며 처리 속도와 ETA는 이번 세션 기준입니다.
최종 Verified, Step 9793, 2,465,943프레임을 확인하고 /kaggle/working/real_diffusion_offline/을 저장합니다.
도중에 세션이 끝나면 real4367_diffusion_resume.pt, progress.json, coverage.csv 파일이 저장됐는지 확인하세요.
다음 세션에서 같은 입력에 최신 03 Output까지 추가한 뒤 Run All을 누르면 마지막 저장 블록에 이어서 학습합니다.
""")
    files = [folder/"01_SO101_Raw_CPU.ipynb",
             *(folder/f"02_SO101_Preprocess_CPU_{n:02d}.ipynb" for n in range(1,len(jobs.PARTS)+1)),
             folder/"03_SO101_Diffusion_GPU_3317.ipynb",guide]
    archive = folder/"SO101_3316_Notebooks.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, file.name)
    print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--keep-raw", action="store_true", help="Update 02 and 03 only")
    parser.add_argument("--offline", action="store_true", help="Package only the verified eight-input GPU draft")
    parser.add_argument("--repair", type=Path, help="Generate a standalone CPU repair notebook from a saved rgb-part-NNN.json")
    args = parser.parse_args()
    if args.offline:
        with TemporaryDirectory() as tmp:
            jobs.BASE = Path(tmp)
            offline(args.folder)
    elif args.repair:
        part = json.loads(args.repair.read_text())
        lo, hi = part["start"], part["stop"]
        index = list(jobs.PARTS).index((lo,hi))+1
        args.folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as tmp:
            jobs.BASE = Path(tmp)
            second(args.folder, index, lo, hi, repair_manifest=args.repair)
    else:
        build(args.folder, keep_raw=args.keep_raw)
