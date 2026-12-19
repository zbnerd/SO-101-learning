"""Render a new private manual-run T4 x2 notebook. Does not submit or execute it."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
STEM = "so101-phase10-route-ddim"


def build(out):
    out.mkdir(parents=True,exist_ok=True)
    meta = dict(id="geekdele/"+STEM,title="SO101 Phase10 Route DDIM",code_file=STEM+".ipynb",
                language="python",kernel_type="notebook",is_private=True,enable_gpu=True,enable_tpu=False,
                enable_internet=False,keywords=[],dataset_sources=[],competition_sources=[],model_sources=[],
                kernel_sources=["geekdele/so101-phase09-expert-"+s for s in ("train-a","train-b","validation")])
    card = json.loads((ROOT/"results/phase09-adapt-v1/prefix.json").read_text())["split"]["100"]
    assert len(card["train"])==100 and len(card["validation"])==13
    cells = []
    def code(text):
        cells.append(dict(cell_type="code",source=text,metadata={},execution_count=None,outputs=[]))
    def md(text):
        cells.append(dict(cell_type="markdown",source=text,metadata={}))

    md("""# 10k · 장기 운반 경로 후보 생성
Run All 후 왼쪽 Table of contents에서 **학습 진행률**을 선택하세요. 비공개 T4 두 장을 쓰는 별도 실험입니다.
한 번에 두 모델씩 43·47, 53·59를 학습합니다. 시드별 800회, 배치 32로 총 3,200회입니다.
데이터 확인을 포함한 예상 시간은 2~6분이며 실행 전 추정치입니다. 진행률 표시줄에서 실제 ETA를 확인하세요.

고전 제어기의 엄격 성공 Train 시연 100개, Validation 13개의 해시와 구간을 확인합니다.
현재 상단·손목 RGB와 관절 상태, 지난 명령으로 1초·2.17초·3.33초 뒤 팔 5축의 변화량을 추정합니다.
기존 집게 제어용 모델과 별도로 조건부 확산 모델을 학습합니다.
Validation 시연당 경유점 후보 8개와 명령 오차를 저장합니다. 안전 승인, 실제 물리 실행과 독립 평가에는 사용하지 않습니다.

100회마다 /kaggle/working/routes_ddim 에 상태를 저장합니다. 해당 폴더가 남은 세션에서 Run All 하면 재개합니다.
저장하지 않은 Draft를 삭제하면 출력이 사라질 수 있습니다. Verify 완료 후 Save Version → Quick Save →
Advanced Settings → Save Output을 선택하세요.""")
    code("""import sys, importlib
from pathlib import Path
work = Path('/kaggle/temp/route_ddim')
work.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(work))""")
    for f in ("phase09_scale","phase10_routes_diffusion","phase10_routes_gpu"):
        code("%%writefile /kaggle/temp/route_ddim/"+f+".py\n"+(ROOT/"research"/(f+".py")).read_text())
    helper = (ROOT/"research/phase09_extend_progress.py").read_text().split("def show_training")[0]
    code(helper+"\ncard = "+repr(card))
    md("""# 학습 진행률
첫 번째 tqdm은 시연 해시 검사, 두 번째는 전체 학습 Step입니다. 현재 모델, Epoch, Step, Loss와 ETA를 표시합니다.
100회마다 GPU 사용률, VRAM과 고정 노이즈 Validation Loss를 기록합니다. 마지막 줄의
`Verified checkpoints 4/4`를 확인하세요.""")
    code("""for name in ('phase09_scale','phase10_routes_diffusion','phase10_routes_gpu'):
    sys.modules.pop(name,None)
importlib.invalidate_caches()
from phase10_routes_gpu import show_training
show_training(card,gpu_status)""")
    nb = dict(cells=cells,nbformat=4,nbformat_minor=4,metadata=dict(
              kernelspec=dict(display_name="Python 3",language="python",name="python3")))
    for c in cells:
        if c["cell_type"]=="code":
            body = c["source"]
            compile(body.split("\n",1)[1] if body.startswith("%%") else body, STEM, "exec")
    (out/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))


def snapshot(folder,saved):
    from phase09_extend_receipt import receipt
    result = receipt(folder,saved,1,True)
    assert result["version"]=="geekdele/"+STEM+"/1"
    result.update(submission="--no-run",runs=0,target="/kaggle/working/routes_ddim/results.json")
    dest = ROOT/"results/phase10-routes-v1"
    dest.mkdir(exist_ok=True,parents=True)
    (dest/"planner_gpu.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    if len(sys.argv)==2:
        build(Path(sys.argv[1]))
    else:
        snapshot(*map(Path,sys.argv[1:]))
