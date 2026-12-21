"""Prepare independent private CPU and manual GPU notebooks for cached real observations."""
from pathlib import Path
import sys
from phase10_rpl_draft import OUT,R,load,save,digest,create,VISION_INPUTS,YOLO

CACHE=["geekdele/so101-cache-cpu-4367-"+("repair-01" if i==1 else f"part-{i:02d}")+"/2" for i in range(1,7)]
SPLIT="f2fb0ee9e5976490b52785e07d68c44977c948f1268cfab483ebae6a1f8b0dfd"


def sample(folder):
    cfg=dict(cache=load(R.parent/"results/phase09-vault-v1/contract.json")["index"],split=SPLIT)
    create(folder,"real-views",cfg,["phase10_rpl_real"],CACHE+["geekdele/so101-phase01-pca/1"],
           title="실물 카메라 캐시 · 6개 구간과 기존 분할")


SETUP="""import phase05_yolo_check as pin
Path('/kaggle/temp/so101_yolo_cpu/Ultralytics').mkdir(parents=True,exist_ok=True)
(work/'torch_kernels').mkdir(exist_ok=True)
os.environ.update(YOLO_OFFLINE='True',YOLO_AUTOINSTALL='False',OMP_NUM_THREADS='2',
                  WANDB_MODE='disabled',PIP_QUIET='1',PYTORCH_KERNEL_CACHE_PATH=str(work/'torch_kernels'))
pin.install(next(pin.ROOT.rglob(pin.WHEEL)))
"""
MODULES=["phase05_yolo_check","phase10_rpl_vision","phase10_rpl_bin"]
VIEWS="geekdele/so101-rpl-real-views/3"


def labels(folder):
    info=load(OUT/"real-views/sample.json")
    assert info["test_images"]==0 and info["split"]==SPLIT
    cfg=dict(sample=digest(OUT/"real-views/sample.json"),source=VIEWS)
    create(folder,"real-labels",cfg,MODULES+["phase10_rpl_labels"],VISION_INPUTS+[VIEWS],YOLO,
           setup=SETUP,title="실물 상단 카메라 · 목적지 약한 라벨과 모델 입출력 점검")


DATA=VISION_INPUTS+["geekdele/so101-rpl-masks/3","geekdele/so101-rpl-real-labels/1"]
IO=MODULES+["phase10_rpl_transfer"]


def config():
    info=load(OUT/"real-labels/quality.json")
    assert (info["sample"]==digest(OUT/"real-views/sample.json") and info["verified"] and
            info["classes"]==["plastic_bin"] and info["optimizer_steps"]==0)
    sim=digest(OUT/"masks/masks.csv")
    real=info["index"]
    from hashlib import sha256
    return dict(sim=sim,real=real,mixed=sha256((sim+real).encode()).hexdigest(),seed=803,
                counts=dict(sim=[576,144],real=[info["train"],info["validation"]],
                            mixed=[576+info["train"],144+info["validation"]]))


def check(folder):
    create(folder,"transfer-check",config(),IO+["phase10_rpl_transfer_check"],DATA,YOLO,
           setup=SETUP,title="실물과 MuJoCo의 목적지 마스크 및 가중치 호환성 검사")


def sim2real(folder):
    cfg=config()
    audit=load(OUT/"transfer-check/transfer.json")
    assert audit["verified"] and not audit["optimizer_steps"]
    for key in cfg["counts"]:
        item=audit["io"][key]
        assert [item["train"],item["validation"]]==cfg["counts"][key] and item["index"]==cfg[key]
    for module in IO:
        assert audit["sources"][module]==digest(R/(module+".py"))
    cfg.update(batch=16,epochs=6,loss=["box","mask","cls","dfl"],lr=.0005)
    modules=IO+["phase10_rpl_train","phase10_rpl_progress"]
    create(folder,"sim2real",cfg,modules,DATA,YOLO,gpu=True,setup=SETUP,
           title="Real → Simulation → Real · YOLO11n-Seg · 목적지 통")
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]+="""

Run All로 실물 B부터 시작한다. 각 단계는 6에폭이다. 경로와 설정이 달라 이전 합성 6종 실험과 섞이지 않는다.

|순서|실험|입력|초기 가중치|
|---|---|---|---|
|1|B|실물|YOLO11n-Seg|
|2|A|MuJoCo|YOLO11n-Seg|
|3|C|MuJoCo|B 최종|
|4|D|실물|A 최종|
|5|E|혼합|YOLO11n-Seg|
|6|G|실물|C 최종|

같은 상단 RGB 해상도와 통 한 클래스만 비교한다. 실물 마스크는 투명 통의 외곽을 근사한 자동 라벨이다.
검증 AP는 해당 라벨과의 일치도다. 학습 후 별도 비공개 CPU에서 실물 검토 표본과 신규 MuJoCo 배치를 평가한다.
단계별 전체 로그, best.pt, final.pt, progress.json, 교대 저장본은 /kaggle/working/rpl_bin_실험문자/ 에 저장한다.
마지막 완료 문구가 나오면 6개 폴더 모두 Save Output으로 저장한다."""
    cells[-1]["source"]="""from phase10_rpl_progress import run
from phase10_rpl_transfer import STAGES
import math
cmd=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2','phase10_rpl_train.py']
sizes=[math.ceil(config["counts"][key][0]/config["batch"])*config["epochs"] for key,_ in STAGES.values()]
screen=None
for i,(tag,(key,parent)) in enumerate(STAGES.items()):
    n,v=config["counts"][key]
    stage=dict(config,kind="bin_"+tag,stage=tag,index=config[key],train=n,validation=v,
               sequence=f"{i+1}/{len(STAGES)} {tag}",offset=sum(sizes[:i]),all_steps=sum(sizes))
    if parent:
        source=Path("/kaggle/working")/("rpl_bin_"+parent)/"final.pt"
        stage["init_sha256"]=hashlib.sha256(source.read_bytes()).hexdigest()
    (work/'rpl.json').write_text(json.dumps(stage))
    screen=run(work,cmd,stage,screen)
print("6개 실험 완료 · Save Version → Quick Save → Advanced Settings → Save Output")"""
    compile(cells[-1]["source"],"sim2real","exec")
    save(path,book)


def coverage(folder):
    cfg=dict(cache=load(R.parent/"results/phase09-vault-v1/contract.json")["index"],split=SPLIT)
    create(folder,"coverage",cfg,["phase10_rpl_real","phase10_rpl_coverage"],
           CACHE+["geekdele/so101-phase01-pca/1"],title="전체 실물 캐시 · 학습 범위와 카메라 메타데이터")


def receipt(folder):
    cfg=load(OUT/"sim2real-v2/saved.json")
    create(folder,"receipt-v2",cfg,["phase10_rpl_receipt"],["geekdele/so101-rpl-sim2real/2"],
           title="저장한 6개 조건의 마지막 가중치와 재개 파일 대조")


def field(folder,version=0):
    cfg=config()
    data=load(OUT/"real-labels/quality.json")
    cfg.update(review=data["review"],cross=digest(OUT/"cross/cross.csv"),version=version)
    inputs=VISION_INPUTS+[DATA[-1],"geekdele/so101-rpl-cross/2"]
    if version:
        if version<2 or not (OUT/f"sim2real-v{version}/saved.json").exists():
            raise ValueError("Verify the saved GPU version and all six final files first")
        inputs.append(f"geekdele/so101-rpl-sim2real/{version}")
        from phase10_rpl_draft import module_text
        from hashlib import sha256
        cfg["train_sources"]={s:sha256(module_text("sim2real",s).encode()).hexdigest()
                              for s in IO+["phase10_rpl_train","phase10_rpl_progress"]}
        test=load(OUT/"field-check/interface.json")
        assert all(test["sources"][s]==digest(R/(s+".py")) for s in IO+["phase10_rpl_field"])
    create(folder,f"field-v{version}" if version else "field-check",cfg,IO+["phase10_rpl_field"],inputs,YOLO,
           setup=SETUP,title="실물 검토 표본과 신규 MuJoCo 배치 · 최종 에폭 외부 대조")


if __name__=="__main__":
    if sys.argv[1]=="field":
        field(Path(sys.argv[2]),int(sys.argv[3]))
    else:
        {"real-views":sample,"real-labels":labels,"transfer-check":check,
         "sim2real":sim2real,"field-check":field,"coverage":coverage,"receipt-v2":receipt}[sys.argv[1]](Path(sys.argv[2]))
