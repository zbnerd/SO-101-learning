"""Build the full one-epoch real plus randomized MuJoCo stream. Never start GPU from here."""
from pathlib import Path
import sys
from phase10_full_book import OUT,INPUTS,COMMON,VISION_INPUTS,YOLO,SETUP,settings,load,digest,save,create

SOURCES=COMMON+["phase10_rpl_train","phase10_rpl_progress","phase10_full_label","phase10_full_batches",
                "phase10_resume_amp","phase10_full_train","phase10_full_progress","phase10_full_protocol",
                "phase10_mix_data","phase10_whole_data"]
DATA=INPUTS+VISION_INPUTS+["geekdele/so101-rpl-full-continue/2","geekdele/so101-rpl-mix-bank/1"]


def config():
    old=load(OUT/"mix-select/screen.json")["config"]
    assert old["inventory"]==digest(OUT/"full-real-v2/inventory.json")
    assert old["bank"]==load(OUT/"mix-bank/bank_info.json")["manifest"]
    assert all(old[k]==v for k,v in settings().items())
    return dict(old,batch=64,val_batch=32,save_steps=200,epochs=1,lr=.0005,
                real=1186545,simulation=3559635,base_scenes=2000,ratio=25,version=1)


def check(folder):
    create(folder,"whole-check",config(),SOURCES+["phase10_whole_check"],DATA,YOLO,setup=SETUP,
           title="전체 혼합 · 289블록 입력과 양쪽 순위의 첫 배치 및 꼬리 검사")


def whole(folder):
    cfg=config()
    proof=load(OUT/"whole-check/whole_check.json")
    assert proof["verified"] and proof["optimizer_steps"]==0 and len(proof["checks"])==8
    assert proof["steps"]==[74160,3923] and proof["train"]==cfg["real"] and proof["validation"]==125507
    assert all(v==proof["config"][k] for k,v in cfg.items() if k!="sources")
    create(folder,"whole-mix",cfg,SOURCES+["phase10_whole_train","phase10_whole_progress"],DATA,YOLO,
           gpu=True,setup=SETUP,title="실물 적격 전체 1,186,545장 + 무작위화 합성 3,559,635회")
    assert all(cfg["sources"][k]==proof["config"]["sources"][k] for k in SOURCES)
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]+="""

통 분할 한 클래스. 캐시 289블록의 적격 상단 Train 2,084시연 1,186,545장을 빠짐없이 한 번 사용한다.
실물 한 장마다 기존 무작위화 MuJoCo Train 2,000개 중 세 장을 뽑아 위치·회전·크기·밝기를 실시간 변형한다.
합성 3,559,635회는 반복과 변형을 포함한다. 일반 사전학습 YOLO11n-seg에서 새로 시작한다.
총 4,746,180장, 74,160스텝. 125,507장 검증은 실물 자동 라벨 일치도다. 실물 Test를 제외한다."""
    cells[-2]["source"]="""> **Run All · T4 × 2**\n\n처음 25스텝과 이후 200스텝마다 재개본 2개를 교대로 저장한다.
9시간 예산에 도달하면 부분 저장 후 멈춘다. Save Version → Quick Save → Advanced Settings → Save Output으로 보존한다.
새 세션에서 이전 저장본을 Input으로 연결하고 Run All을 누르면 재개한다. 저장 경로는 /kaggle/working/rpl_whole_mix/ 이다."""
    cells[-1]["source"]="from phase10_whole_progress import run\nrun(work,config,hours=9.0)"
    compile(cells[-1]["source"],"whole-mix","exec")
    save(path,book)


if __name__=="__main__":
    {"whole-check":check,"whole-mix":whole}[sys.argv[1]](Path(sys.argv[2]))
