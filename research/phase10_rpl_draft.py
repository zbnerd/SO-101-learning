"""Create private offline GPU drafts and CPU input checks. Does not submit any kernel."""
import json
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
from phase10_rpl_notebook import R, OUT, save, load, digest

VISION_INPUTS=["geekdele/so101-phase05-yolo-check/1"]
YOLO=["ultralytics/yolo11-seg/PyTorch/default/1"]
V1="7534a779364ce383973f1622b1bbc1c17b20dec7"


def module_text(job,name):
    if job in ("repeat-804","repeat-805") and name=="phase10_mix_receipt":
        return subprocess.check_output(["git","show","a337291d4ea8bf7433cbb0c7f292601e4db9c5d9:research/"+name+".py"],cwd=R,text=True)
    if (job,name) in (("mix-screen-audit","phase10_mix_receipt"),("mix-repeat","phase10_mix_data")):
        return subprocess.check_output(["git","show","ca98e80508fc0420c57d041c2ce04076fe0761e1:research/"+name+".py"],cwd=R,text=True)
    if job in ("mix-inputs","mix-screen") and name=="phase10_mix_data":
        return subprocess.check_output(["git","show","8415b51fef64e4fa5c1b723e7eac3ae95160ea31:research/"+name+".py"],cwd=R,text=True)
    if ((job=="full-continue-receipt-v2" and name=="phase10_full_receipt")
            or (job in ("full-real","full-check","actions-real","action-check","actions-guard",
                         "full-continue","sim2real","field") and name=="phase10_rpl_train")
            or (job=="actions-real" and name in ("phase10_action_train","phase10_action_progress"))
            or (job=="full-continue" and name=="phase10_resume_amp")):
        parent="250eea1f7648d79c8e63f560ca4a3ddaf7c881a7"
        return subprocess.check_output(["git","show",parent+":research/"+name+".py"],cwd=R,text=True)
    if job in ("full-real","full-check","actions-real","actions-guard","action-check") and name=="phase10_full_train":
        parent="62d1c3947d7b121b2c6f7917c0af25bc23f34b79"
        return subprocess.check_output(["git","show",parent+":research/"+name+".py"],cwd=R,text=True)
    # Rebuilding the two archived drafts must reproduce their exact checkpoint signatures.
    if job in ("seg","routes","check") and name in ("phase10_rpl_train","phase10_rpl_vision"):
        return subprocess.check_output(["git","show",V1+":research/"+name+".py"],cwd=R,text=True)
    return (R/(name+".py")).read_text()


def create(folder,job,config,modules,kernels,models=(),gpu=False,setup="",title=""):
    folder.mkdir(exist_ok=True,parents=True)
    cells=[]
    def cell(source,mode="code"):
        c=dict(source=source,metadata={},cell_type=mode)
        if mode=="code":
            c.update(outputs=[],execution_count=None)
            compile(source,job,"exec")
        cells.append(c)
    slug="so101-rpl-"+job
    cell("# Phase 10 · "+title+"\n\n"+("비공개 T4 × 2 학습. Run All로 시작하고 종료 시 Save Version → Quick Save → Advanced Settings → Save Output으로 저장한다. 같은 세션 재실행은 최신 체크포인트를 복원한다. 새 세션에서는 이전 저장 버전의 Output을 Input으로 추가해야 한다. 저장하지 못한 세션의 파일은 복구할 수 없다." if gpu else "기존 비공개 입력만 사용하며 모델 파라미터를 갱신하지 않는다."),"markdown")
    if gpu:
        cell("import torch\nassert torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2)), 'T4 × 2 설정을 확인하세요.'")
    cell("from pathlib import Path\nimport os,sys,json,subprocess,hashlib,tempfile\nPath('/kaggle/temp').mkdir(exist_ok=True,parents=True)\nwork=Path(tempfile.mkdtemp(dir='/kaggle/temp',prefix='rpl_'))")
    texts={s:module_text(job,s) for s in modules}
    config["sources"]={s:sha256(texts[s].encode()).hexdigest() for s in modules}
    for name in modules:
        path=R/(name+".py")
        code=texts[name]
        compile(code,name,"exec")
        cell(f"src={code!r}\nassert hashlib.sha256(src.encode()).hexdigest()=={config['sources'][name]!r}\n(work/{path.name!r}).write_text(src)")
    cell(f"config={config!r}\n(work/'rpl.json').write_text(json.dumps(config))\nsys.path.insert(0,str(work))\n"+setup)
    if gpu:
        cell("## 학습과 저장\n전역 진행률, 누적 손실, 세부 손실, 남은 시간, 두 GPU의 처리 수와 사용률을 표시한다. 20스텝 및 에폭마다 저장한다. 오류가 나면 로그와 저장 폴더를 보존한다.","markdown")
        cmd=["-m","torch.distributed.run","--standalone","--nproc_per_node=2","phase10_rpl_train.py"]
    else:
        cmd=[modules[-1]+".py"]
    if gpu and "phase10_rpl_progress" in modules:
        cell(f"from phase10_rpl_progress import run\nrun(work,[sys.executable,'-u',*{cmd!r}],config)")
    else:
        cell(f"subprocess.run([sys.executable,'-u',*{cmd!r}],cwd=work,check=True)")
    meta=dict(id="geekdele/"+slug,title="SO101 RPL "+job.title(),code_file=slug+".ipynb",language="python",
              kernel_type="notebook",is_private=True,enable_gpu=gpu,enable_tpu=False,enable_internet=False,
              dataset_sources=[],competition_sources=[],kernel_sources=kernels,model_sources=list(models))
    if gpu:
        meta["machine_shape"]="NvidiaTeslaT4"
    save(folder/"kernel-metadata.json",meta)
    save(folder/meta["code_file"],dict(cells=cells,metadata={"kernelspec":dict(name="python3",display_name="Python 3",language="python")},nbformat=4,nbformat_minor=4))


def vision(folder,job,version):
    cfg=dict(index=digest(OUT/"masks"/"masks.csv"),seed=803,kind="seg",epochs=24,batch=16,lr=.0005,
             loss=["box","mask","cls","dfl"],version=version)
    modules=["phase05_yolo_check","phase10_rpl_vision"]
    gpu=job=="seg"
    if gpu:
        info=load(OUT/"check/verified.json")
        assert info["index"]==cfg["index"] and info["verified"] and info["files"]==1440
    modules.append("phase10_rpl_train" if gpu else "phase10_rpl_check")
    setup="""import phase05_yolo_check as pin
pin.install(next(pin.ROOT.rglob(pin.WHEEL)))
os.environ.update(YOLO_OFFLINE='True',YOLO_AUTOINSTALL='False',OMP_NUM_THREADS='2',WANDB_MODE='disabled')
print('검증한 입력',config['index'],'학습 에폭',config['epochs'] if torch_gpu else 0)""".replace("torch_gpu",repr(gpu))
    create(folder,job,cfg,modules,VISION_INPUTS+["geekdele/so101-rpl-masks/"+str(version)],YOLO,gpu,setup,
           "YOLO11n-Seg · 목적지와 물체" if gpu else "RGB와 분할 라벨 및 모델 입력 대조")


if __name__=="__main__":
    vision(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))


def reuse(folder):
    pair=load(R.parent/"results/phase09-pair-v1/training.json")
    weights=load(R.parent/"results/phase09-pair-v1/weights.json")
    cfg=dict(cache=load(R.parent/"results/phase09-vault-v1/contract.json")["index"],
             exports={k:dict(resume_sha256=weights[k+"_real4367"]["resume"],export_sha256=weights[k+"_real4367"]["sha256"]) for k in pair["models"]})
    kernels=["geekdele/so101-cache-cpu-4367-"+("repair-01" if j==1 else f"part-{j:02d}")+"/2" for j in range(1,7)]
    create(folder,"reuse",cfg,["phase09_real_models","phase10_rpl_reuse"],kernels+[pair["pair"],pair["diffusion"]],
           title="실물 캐시와 세 정책 가중치의 읽기 전용 대조")


def routes(folder,job,version=2):
    pair=load(R.parent/"results/phase09-pair-v1/training.json")
    weights=load(R.parent/"results/phase09-pair-v1/weights.json")
    inputs=[pair["pair"],pair["diffusion"]]
    cfg=dict(exports={k:weights[k+"_real4367"]["sha256"] for k in pair["models"]})
    modules=["phase09_real_models","phase10_rpl_routes"]
    runs={j:{s:digest(OUT/j/(s+".csv")) for s in ("receipts","trials")} for j in ("episodes","bridge")}
    if job=="paths":
        cfg.update(runs=runs)
        modules+=["phase09_expert","phase09_expert_pack","phase10_rpl_bundle"]
        create(folder,job,cfg,modules,inputs+["geekdele/so101-rpl-"+k+"/1" for k in runs],
               title="9u 센서 시각·적용 명령·경로 모델 입력 검증")
        return
    assert job=="routes"
    info=load(OUT/"paths/paths.json")
    assert info["verified"] and info["runs"]==runs and info["attempts"]==80
    modes=list(info["models"])
    assert len(modes)==6
    cfg.update(index=info["index"],seed=803,epochs=16,batch=32,lr=.0005,loss=["trajectory","duration"],modes=modes)
    modules.append("phase10_rpl_train")
    create(folder,job,cfg,modules,inputs+["geekdele/so101-rpl-paths/"+str(version)],gpu=True,
           title="목적지 조건부 경로 생성 · BC, ACT, Diffusion · 초기화 비교")
    f=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(f)
    cells=book["cells"]
    cells[0]["source"]+="\n\n세 모델별 무작위 초기화와 실물 시각 인코더 동결 전이를 차례로 실행한다. 각 16에폭이며 검증 MAE와 시간을 기준으로 모델을 저장한다. 생성 경로에는 실행 권한이 없다."
    last=cells[-1]
    last["source"]="""for i,kind in enumerate(config['modes'],1):
    print(f"경로 모델 {i}/{len(config['modes'])} · {kind}",flush=True)
    (work/'rpl.json').write_text(json.dumps(dict(config,kind=kind)))
    """+last["source"]
    compile(last["source"],job,"exec")
    save(f,book)
