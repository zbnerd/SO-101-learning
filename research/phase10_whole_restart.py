"""Prepare an offline CPU audit and a manual continuation with the original Whole-Mix config."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from phase09_adapt_archive import source
from phase10_whole_book import whole,OUT,load,save,create,SETUP,VISION_INPUTS,YOLO
from phase10_rpl_live import MODULES

BACKUP="geekdele/so101-rpl-whole-backup-45400"
FILES={"resume-0.pt":"f62d3fa9abdee929e9b91f1c120c9e1e21a3b71cf3270bbfdd75121353861806",
       "resume-1.pt":"0401d4bd849972b1d0d45df34e274ed961c61c5ecaadb01008d1a8ce6f2b7246"}


def original(folder):
    whole(folder)
    meta,cells=source(folder)
    old=load(OUT/"whole-mix/run.json")
    assert sha256(json.dumps(cells).encode()).hexdigest()==old["source"]
    assert meta["id"]==old["id"] and meta["kernel_sources"]==old["inputs"]
    line,=[c.splitlines()[0][7:] for c in cells if c.startswith("config=")]
    return sha256(json.dumps(ast.literal_eval(line),sort_keys=True).encode()).hexdigest()


def audit(folder):
    with TemporaryDirectory() as tmp:
        signature=original(Path(tmp))
    cfg=dict(files=FILES,signature=signature,dataset=BACKUP)
    create(folder,"whole-backup-check",cfg,MODULES+["phase10_rpl_receipt","phase10_whole_backup"],
           VISION_INPUTS,YOLO,setup=SETUP,title="Whole-Mix · 45,200 및 45,400스텝 백업 무결성 검사")
    meta=load(folder/"kernel-metadata.json")
    meta["dataset_sources"]=[BACKUP]
    save(folder/"kernel-metadata.json",meta)


# Keep this cell outside the frozen 20 source modules and the hashed training config.
STAGE="""from phase10_full_label import identity, copy_file
from phase10_full_train import latest
from phase10_rpl_train import atomic, dump
from phase10_whole_progress import OUT,run

if identity(config)!=proof['signature']:
    raise ValueError('기존 학습 설정 불일치')
def file_hash(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def restore():
    OUT.mkdir(parents=True,exist_ok=True)
    for entry in proof['slots']:
        name=entry['file']
        src,=[p for p in Path('/kaggle/input').rglob(name) if p.stat().st_size==entry['bytes']
              and file_hash(p)==entry['sha256']]
        dest=OUT/name
        if not dest.exists():
            atomic(dest,lambda f:copy_file(src,f))
            if file_hash(dest)!=entry['sha256']:
                raise ValueError('재개본 복사 오류')
    saved=latest(OUT,proof['signature'])
    if not saved or saved[0]['step']<proof['slots'][-1]['step']:
        raise ValueError('복구할 체크포인트가 없습니다. 처음부터 실행하지 않습니다.')
    ck,path=saved
    if ck['cursor']!=ck['step'] or ck['config']!=config or ck['world_size']!=2:
        raise ValueError('체크포인트 진행 위치 또는 설정 오류')
    if ck['step']==proof['slots'][-1]['step'] and file_hash(path)!=proof['slots'][-1]['sha256']:
        raise ValueError('45,400 저장본 해시 불일치')
    if not (OUT/'backup.json').exists():
        dump(OUT/'backup.json',proof)
    print('복원 확인',path.name,'Step',ck['step'],'검증 Step',ck['validation_step'],'GPU별 처리량',ck['rank_samples'])

restore()
run(work,config,hours=9.0)
"""


def require_proof(proof,signature):
    if not (proof["verified"] and proof["optimizer_steps"]==proof["commands"]==0
            and proof["signature"]==proof["config"]["signature"]==signature and proof["config"]["dataset"]==BACKUP
            and proof["config"]["files"]==FILES and [r["step"] for r in proof["slots"]]==[45200,45400]
            and [r["file"] for r in proof["slots"]]==["resume-1.pt","resume-0.pt"]
            and {r["file"]:r["sha256"] for r in proof["slots"]}==FILES
            and all(r["rng_ranks"]==2 and r["optimizer_states"]>0 and r["rank_samples"]==[32*r["step"]]*2
                    for r in proof["slots"])):
        raise ValueError("Missing or inconsistent read-only Whole-Mix audit")


def resume(folder):
    proof=load(OUT/"whole-backup-check/backup.json")
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        signature=original(path)
        require_proof(proof,signature)
        meta=load(path/"kernel-metadata.json")
        book=load(path/meta["code_file"])
    slug="so101-rpl-whole-resume"
    meta.update(id="geekdele/"+slug,title="SO101 RPL Whole Resume",dataset_sources=[BACKUP],
                code_file=slug+".ipynb")
    cells=book["cells"]
    cells[0]["source"]="""# Whole-Mix · Step 45,400에서 이어서 학습
T4 두 장에서 Run All을 한 번 누른다. 검증된 두 재개본이 이미 연결돼 있다.
실물 726,400장과 무작위화 합성 2,179,200회를 처리했다. 45,401스텝부터 이어간다.
같은 세션이나 추가 연결한 저장본이 더 최근이면 그 지점을 우선한다. 원래 학습 설정을 유지한다."""
    cells[-2]["source"]="""## 이어서 학습
처음에 복원한 Step을 확인한다. 원래 설정과 재개 파일이 없으면 시작하지 않는다.
누적 손실과 처리 수는 복구된다. 상세 이력은 복구 이후 기록부터 보존된다.
200스텝 간격으로 두 파일을 교대로 저장한다. 종료하면 Save Version → Quick Save →
Advanced Settings → Save Output으로 보존한다. 다음 세션에서 더 최근 저장본은 별도로 Input에 추가한다."""
    cells[-1]["source"]="proof="+repr(proof)+"\n"+STAGE
    compile(cells[-1]["source"],slug,"exec")
    folder.mkdir(parents=True,exist_ok=True)
    save(folder/"kernel-metadata.json",meta)
    save(folder/meta["code_file"],book)


if __name__=="__main__":
    {"whole-backup-check":audit,"whole-resume":resume}[sys.argv[1]](Path(sys.argv[2]))
