"""Generate private preprocessing notebooks. No uploads or GPU runs here."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"experiments"
SAMPLE = "geekdele/so101-bench-real-sample"
EARLY = ["geekdele/so101-phase09-real-media-01", "geekdele/so101-phase09-real4367-next"]
RAW = ["geekdele/so101-vault-raw-3"]


def make(tag, intro, sources, modules, run, *, datasets=(SAMPLE,), internet=False, version=1):
    slug = "so101-vault-"+tag
    dest = BASE/(slug+f"-v{version}")
    dest.mkdir(exist_ok=True, parents=True)
    meta = dict(id="geekdele/"+slug, title="SO101 Vault "+tag.replace("-", " ").title(),
                code_file=slug+".ipynb", language="python", kernel_type="notebook",
                is_private=True, enable_internet=internet, enable_gpu=False, enable_tpu=False,
                dataset_sources=list(datasets), kernel_sources=sources)
    cells = [dict(cell_type="markdown", metadata={}, source="# 9r-g · "+intro)]
    for module in modules:
        path = HERE/("phase09_"+module)
        code = path.read_text()
        if path.suffix == ".py":
            compile(code, path.name, "exec")
        cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                          source=f"%%writefile /kaggle/working/{path.name}\n"+code))
    compile(run, slug, "exec")
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=run))
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3",
              language="python")), nbformat=4, nbformat_minor=4)
    (dest/meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False))
    (dest/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    return dest


def raw(i):
    return make(f"raw-{i}", f"실물 원본 추가 확보 {i-2}/3\n기존 영상 84개를 제외하고 누락 파일만 받아 크기와 해시를 검증합니다.",
                EARLY, ["real_media.json", "real_media.py", "vault.py"],
                f"from phase09_vault import stage\nstage({i})", internet=True)


SAVED = ["geekdele/so101-phase09-real4367-diffusion", "geekdele/so101-phase09-real4367-resume"]
AV1 = "geekdele/so101-bench-real-av1-4367"
RGB = "geekdele/so101-bench-real-rgb-4367"
MEDIA_MODULES = ["real_media.json", "real_media.py", "vault.py"]
AUDIT = ["real_models.py", "real_stream.py", "real_train.py", "resume_state.py", "vault_state.py"]


def upload_raw():
    script = """from phase09_vault_send import send
from phase09_vault_state import inspect_cpu
try:
    inspect_cpu()
except Exception as exc:
    print("Checkpoint audit failed", repr(exc)[:220], flush=True)
send()"""
    return make("raw-4", "실물 원본 영구 저장 준비와 복원 검사\n기존 입력을 활용하고 새로 받은 파일은 검증 후 비공개 저장소로 전송합니다.",
                EARLY+RAW+SAVED, MEDIA_MODULES+AUDIT+["vault_send.py"],
                script, datasets=[SAMPLE, AV1+"-writes"], internet=True, version=2)

CODEC = ["real_media.py", "real_media.json", "real_stream.py", "resume_state.py", "vault_codec.py"]
PARTS = [(0,48),(48,96),(96,145),(145,193),(193,241),(241,289)]


def preprocess(lo, hi):
    return make(f"rgb-{lo:03d}", f"학습 캐시 · 블록 [{lo}, {hi})\n기존 시간 기준과 RGB 변환을 재사용하고 압축 전후의 픽셀 해시를 전수 대조합니다.",
                [], CODEC+["vault.py", "resume_feed.py", "vault_bench.py", "vault_progress.py", "vault_preprocess.py"],
                f"from phase09_vault_preprocess import build\nbuild({lo}, {hi})",
                datasets=[SAMPLE,AV1])


def upload_rgb(intervals):
    return make("rgb-store", "무손실 캐시 영구 저장\n전체 블록과 정합성 검증 후 비공개 Dataset 저장을 준비합니다.",
                [f"geekdele/so101-vault-rgb-{lo:03d}" for lo,_ in intervals],
                CODEC+["vault.py", "vault_send.py"], "from phase09_vault_send import send\nsend(True)",
                datasets=[RGB+"-writes"], internet=True)

def gpu(contract, version=1, *, manual=False):
    """CLI publications pin hashes here. Hand-imported notebooks verify inputs at run time."""
    if manual and contract is not None:
        raise ValueError("Manual notebooks derive their contract from saved outputs")
    if not manual and (not contract or len(contract["index"]) < 2 or
            len(contract["entries"]) != 64 or len(contract["checkpoint"]) != 64
            or contract["frames"] != 2465943):
        raise ValueError("Incomplete cache contract")
    intro = """실물 Diffusion · 오프라인 재개
T4 × 2에서 Run All을 누르고 목차 **학습 진행률**로 이동하세요.
기존 입력 835,181프레임과 1,177개 에피소드를 사용한 Step 3,316부터 복원합니다.
다음 업데이트는 3,317입니다. 이후 체크포인트도 연결했다면 가장 최근 검증 지점부터 재개합니다.
외부 네트워크를 끈 상태에서 마운트된 캐시와 체크포인트만 읽습니다.
원본 MP4 다운로드, FFmpeg 디코딩, Step 0 초기화는 실행하지 않습니다.
종료 시 Quick Save → Advanced Settings → Save Output으로 보존하세요.
작업 기록은 `/kaggle/working/real_diffusion_offline/`에 남습니다.
전체 실물 데이터로 사전학습하므로 성능 검증에는 새 독립 데이터가 필요합니다."""
    files = list(dict.fromkeys(CODEC+AUDIT+["vault.py", "vault_metrics.py", "vault_loader.py",
              "real_progress.py", "resume_progress.py", "vault_progress.py", "resume_train.py"]))
    main = """sys.path.insert(0,str(work))
from phase09_resume_progress import show_resume
show_resume([sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
             "--nproc_per_node=2", "phase09_resume_train.py", str(SESSION_HOURS), "--cache-only"], work)"""
    out = make("diffusion-cache", intro, SAVED, files, main, datasets=[RGB], version=version)
    meta = json.loads((out/"kernel-metadata.json").read_text())
    meta.update(enable_gpu=True, machine_shape="NvidiaTeslaT4")
    nb = json.loads((out/meta["code_file"]).read_text())
    cells = nb["cells"]
    for cell in cells[1:-1]:
        cell["source"] = cell["source"].replace("%%writefile /kaggle/working/",
                                                "%%writefile /kaggle/temp/so101_offline/", 1)
    cells.insert(1, dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
        source="""from pathlib import Path
import os, sys
SESSION_HOURS = 9.5
work = Path("/kaggle/temp/so101_offline")
work.mkdir(parents=True, exist_ok=True)
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")
"""))
    if manual:
        cells[1]["source"] += """inputs = Path("/kaggle/input")
os.environ["SO101_CACHE_ROOT"] = str(inputs)
if len(list(inputs.rglob("timeline.npz"))) != 1:
    raise FileNotFoundError("02 첫 구간의 timeline.npz가 하나만 필요합니다. Add Input을 확인하세요.")
for folder in ("real_diffusion", "real_diffusion_continue"):
    if len(list(inputs.rglob(folder+"/real4367_diffusion_resume.pt"))) != 1:
        raise FileNotFoundError(folder+" 저장본이 없거나 중복입니다. 학습을 시작하지 않습니다.")"""
        cells.insert(-1, dict(cell_type="markdown", metadata={}, source="# 03 · 캐시 검증 진행률\n289개 블록의 누락·중복과 기존 저장본을 먼저 검사합니다."))
        cells.insert(-1, dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                  source="""sys.path.insert(0, str(work))
from phase09_vault_progress import show_audit
show_audit([sys.executable, "-u", "-c",
            "from phase09_vault_state import pin_inputs; pin_inputs()"], work)"""))
    else:
        cells[1]["source"] += """if not Path("/kaggle/input/datasets/geekdele/so101-bench-real-rgb-4367/timeline.npz").is_file():
    raise FileNotFoundError("오프라인 RGB 데이터셋이 필요합니다. 학습을 중단합니다.")"""
        cells.insert(2, dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                             source="%%writefile /kaggle/temp/so101_offline/vault-contract.json\n"+json.dumps(contract)))
    cells.insert(-1, dict(cell_type="markdown", metadata={},
        source="""# 03 · GPU 학습 진행률
Step과 프레임 막대는 이전 세션을 포함합니다. 이번 세션의 처리 속도로 남은 시간을 추정합니다.
누적 평균은 이전 세션의 손실 합을 포함합니다. 각 GPU의 이번 세션 샘플 수 증가를 확인하세요.
CPU 전환 횟수와 시스템 I/O 대기, 데이터 준비, 전송과 DDP 구간은 rank0.jsonl 및 rank1.jsonl에 기록합니다.
GPU 사용률은 10초 간격으로 gpu.jsonl에 남깁니다. 마지막 Verified는 모델 재로딩 확인입니다."""))
    (out/meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False))
    (out/"kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["first", "av1", "cache", "rgb", "gpu"])
    parser.add_argument("--interval", nargs=2, type=int)
    parser.add_argument("--contract", type=Path)
    args = parser.parse_args()
    if args.stage == "first":
        print(raw(3))
    elif args.stage == "av1":
        print(upload_raw())
    elif args.stage == "cache":
        for lo, hi in ([args.interval] if args.interval else PARTS):
            print(preprocess(lo, hi))
    elif args.stage == "rgb":
        print(upload_rgb(PARTS))
    elif args.contract:
        print(gpu(json.loads(args.contract.read_text())))
    else:
        parser.error("Verified cache --contract required")
