"""Package a single private T4 x2 Draft. Never launches training from the CLI."""
import argparse
import json
from pathlib import Path

from phase09_vault_manual import code, emit, markdown, standalone
from phase09_vault_notebook import HERE, PARTS

SLUG = "so101-bc-act-4367-offline"
FILE = "04_SO101_BC_ACT_4367_Offline.ipynb"
MODULES = ("real_media.json", "real_media.py", "real_models.py", "real_train.py",
           "real_stream.py", "real_progress.py", "resume_train.py", "resume_state.py",
           "resume_progress.py", "vault_codec.py", "vault_metrics.py", "pair_feed.py",
           "pair_state.py", "pair_train.py", "pair_progress.py")


def build(folder):
    data = HERE.parent/"results/phase09-vault-v1"
    contract = json.loads((data/"contract.json").read_text())
    contract.pop("checkpoint")
    stats = json.loads((data/"benchmark.json").read_text())
    sources = []
    for i, (lo,hi) in enumerate(PARTS,1):
        row = stats["repair_v2" if i==1 else f"part{i:02d}_v2"]
        if (row["status"]!="COMPLETE" or (row["start"],row["stop_exclusive"])!=(lo,hi)
                or row["manifest_sha256"]!=contract["index"][f"rgb-part-{lo:03d}.json"]):
            raise ValueError(f"Invalid input {i}")
        sources.append(f"{row['kernel']}/{row['version']}")
    meta = dict(id="geekdele/"+SLUG, title="SO101 BC ACT 4367 Offline", code_file=FILE,
                language="python", kernel_type="notebook", is_private=True, enable_gpu=True,
                enable_tpu=False, enable_internet=False, machine_shape="NvidiaTeslaT4",
                dataset_sources=[], kernel_sources=sources)
    setup = code('''from pathlib import Path
import json, os, sys
# 첫 실행은 그대로 두세요. 중단 후 새 세션에서는 저장한 Output을 추가하고
# 중단된 모델을 "bc" 또는 "act"로 지정하면 누락 시 처음부터 학습하지 않습니다.
REQUIRE_RESUME = ""
SESSION_HOURS = 9.5
if REQUIRE_RESUME not in ("", "bc", "act"):
    raise ValueError(REQUIRE_RESUME)
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1", SO101_REQUIRE_RESUME=REQUIRE_RESUME)
Path("/kaggle/temp").mkdir(parents=True, exist_ok=True)''')
    files = []
    for suffix in MODULES:
        path = HERE/("phase09_"+suffix)
        source = path.read_text()
        if path.suffix==".py":
            compile(source,path.name,"exec")
        files.append(code(f"%%writefile /kaggle/temp/{path.name}\n"+source))
    run = code(f'(work/"vault-contract.json").write_text(json.dumps({contract!r},sort_keys=True))\n'+
               '''from phase09_pair_progress import show
result = show([sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
               "--nproc_per_node=2", "phase09_pair_train.py", str(SESSION_HOURS)], work)
if result["kind"]=="act" and result["status"].startswith("Verified"):
    for model in ("bc","act"):
        folder = Path("/kaggle/working")/f"real_{model}_offline"
        info = json.loads((folder/"verified.json").read_text())
        for role in ("bin","resume"):
            name = folder/f"real4367_{model}_{role}.pt"
            if hashlib.sha256(name.read_bytes()).hexdigest()!=info["export_sha256" if role=="bin" else "resume_sha256"]:
                raise ValueError(name)
        print(model.upper(), "저장 확인", info["step"], info["frames"], folder)
else:
    print("부분 완료 · 체크포인트와 로그를 저장한 뒤 다음 세션에서 이어가세요.")''')
    cells = [markdown("""# SO-101 · 실물 4,367개 시연 · BC와 ACT
비공개 · T4 × 2 · 인터넷 끄기. **Run All 한 번**으로 BC 1에폭과 ACT 1에폭을 순서대로 학습합니다.
두 모델은 각각 독립 초기화합니다. 기존 Diffusion은 읽거나 갱신하지 않습니다.
입력은 Repair 01 v2와 Part 02~06 v2입니다. 원본 MP4를 내려받지 않습니다.

각 모델은 30 Hz 관절 시점 2,465,943개와 유효 영상 마스크를 사용합니다. 상단·손목 영상과 관절 이력, 작업 지시가 입력입니다.
BC는 다음 명령의 MSE, ACT는 8개 목표 명령의 유효 구간 MAE를 최소화합니다. 손실 크기로 두 모델의 순위를 정하지 않습니다.
시드 43, 전역 배치 최대 256, AdamW, FP16, 학습률은 BC 0.001, ACT 0.0005입니다. 기존 평가 분할도 학습하므로 새 독립 평가가 필요합니다."""),
             markdown("""## 중단 시 저장과 재개
매 블록 종료 후 각 모델의 resume과 직전 previous 파일을 /kaggle/working에 보존합니다.
브라우저나 학습 프로세스에 문제가 생기면 세션을 종료하기 전에 **Save Version → Quick Save → Advanced Settings → Save Output**을 선택하세요.
저장된 Output을 새 세션 입력으로 추가하면 최신 호환 체크포인트부터 이어갑니다. 완료한 모델은 다시 학습하지 않습니다.
세션 자체가 사라지면 저장하지 않은 작업 파일도 유실될 수 있습니다. 두 모델의 Verified 확인 후에도 꼭 Save Output을 선택하세요."""),
             markdown("""## BC · ACT 학습 진행률
전체 2회 처리와 모델별 1에폭 진행률을 구분합니다. 현재 모델의 속도로 계산한 전체 ETA는 ACT 진입 시 바뀝니다.
각각 Verified와 9,793 Step을 확인하세요. 마지막에 모델별 저장 확인이 출력됩니다."""),
             standalone([setup,*files,run],gpu=True)]
    folder.mkdir(parents=True,exist_ok=True)
    emit(dict(cells=cells,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",
              language="python")),nbformat=4,nbformat_minor=4),folder/FILE,gpu=True)
    (folder/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    build(parser.parse_args().folder)
