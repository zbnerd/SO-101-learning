"""Construct isolated CPU and manual two-T4 jobs. No submission or session management."""
from hashlib import sha256
from pathlib import Path
import sys
from phase10_rpl_live import CACHE,SPLIT,SETUP,MODULES
from phase10_rpl_draft import R,OUT,create,load,save,digest,VISION_INPUTS,YOLO,module_text

INPUTS=CACHE+["geekdele/so101-phase01-pca/1"]
BASE=["phase10_rpl_real","phase10_full_cache"]


def settings():
    return dict(cache=load(R.parent/"results/phase09-vault-v1/contract.json")["index"],split=SPLIT)


def census(folder):
    create(folder,"census",settings(),BASE+["phase10_full_scan"],INPUTS,
           title="실물 Train·Validation 전수 검사 · 모든 카메라와 시연")


TEACHER_INPUTS=INPUTS+VISION_INPUTS+["geekdele/so101-rpl-sim2real/2","geekdele/so101-rpl-real-labels/1"]
COMMON=BASE+MODULES+["phase10_rpl_transfer","phase10_rpl_field","phase10_full_teacher"]


def config():
    tags=load(OUT/"field-v2/field.json")["sha256"]
    return dict(settings(),teachers={k:tags[k] for k in "ED"},review=load(OUT/"real-labels/quality.json")["review"])


def quality(folder):
    create(folder,"consensus",config(),COMMON+["phase10_full_quality"],TEACHER_INPUTS,YOLO,
           setup=SETUP,title="보류한 실물 64개 시연 · 단일·합의·시계열 비교")


def commands(folder):
    weights=load(R.parent/"results/phase09-pair-v1/weights.json")
    cfg=dict(settings(),checkpoints={k:weights[k+"_real4367"]["resume"] for k in ("bc","act","diffusion")})
    pretrain=load(OUT/"reuse/run.json")["inputs"][-2:]
    create(folder,"command-bank",cfg,BASE+["phase09_real_models","phase10_full_commands"],INPUTS+pretrain,
           title="실물 관절·행동 시퀀스와 운반 후보 · 가중치 재사용 검사")


FULL_MODULES=COMMON+["phase10_rpl_train","phase10_rpl_progress","phase10_full_label",
                     "phase10_full_batches","phase10_full_train","phase10_full_progress"]


def full(folder,gpu=True):
    c=load(OUT/"census/census.json")
    qc=load(OUT/"consensus/quality.json")
    cfg=config()
    assert c["completed"] and c["blocks"]==289 and not c["test_examples"]
    assert c["cache"]==cfg["cache"] and c["split"]==SPLIT
    assert qc["teachers"]==cfg["teachers"] and qc["optimizer_steps"]==0 and qc["panels"]==64
    check=qc["counts"]["tracked"]
    assert check["retained"]>0 and check["hit50"]/check["retained"]>=.95
    counts=[sum(x["unique"] for x in c["counts"] if x["split"]==s) for s in ("train","validation")]
    cfg.update(flags=c["sha256"],counts=counts,seed=803,epochs=1,lr=.0005,batch=16,
               infer_batch=32,save_steps=200,quality=digest(OUT/"consensus/quality.json"))
    if gpu:
        proof=load(OUT/"full-check/verified.json")
        assert proof["verified"] and not proof["optimizer_steps"]
        assert all(sha256(module_text("full-real",m).encode()).hexdigest()==proof["sources"][m] for m in FULL_MODULES)
    create(folder,"full-real" if gpu else "full-check",cfg,
           FULL_MODULES+([] if gpu else ["phase10_full_check"]),
           TEACHER_INPUTS+["geekdele/so101-rpl-census/1"],YOLO,gpu=gpu,setup=SETUP,
           title="실물 289블록 · 두 교사로 자동 분할 후 Train 전체 적격 라벨 1 Epoch" if gpu else "실제 캐시와 학습 로더 입출력 검사")
    if not gpu:
        return
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]="""# SO-101 · 실물 캐시 전체 순회 및 목적지 통 분할
비공개 T4 × 2, Internet Off. Run All 한 번으로 289블록 라벨 생성 후 실물 Train 적격 상단 영상 1에폭을 진행한다.
E와 D는 약한 라벨 교사다. 학생은 일반 사전학습 YOLO11n-Seg에서 시작한다. 손목·불일치·미확인 장면은 검수용으로 격리한다.
검증은 자동 라벨 일치도다. 실제 Test, 추가 합성 영상 학습, 운반 정책 학습은 포함하지 않는다.
중단 후 같은 세션에서 Run All 하면 저장된 지점부터 이어진다. 새 세션은 저장한 이전 버전의 Output 전체를 Input으로 연결한다."""
    cells[-2]["source"]="""## 진행률과 저장
라벨 단계는 블록 단위, 학습과 검증은 200스텝마다 교대 저장한다. 9시간 예산에 도달하면 현재 구간을 저장하고 멈춘다.
완료 또는 부분 저장이 표시되면 Save Version → Quick Save → Advanced Settings → Save Output을 선택한다.
저장 전 세션 자체가 사라지면 복구할 수 없다. 출력은 /kaggle/working/rpl_full_real/ 아래 보존한다."""
    cells[-1]["source"]="from phase10_full_progress import run\nrun(work,config,hours=9.0)"
    compile(cells[-1]["source"],"full-real","exec")
    save(path,book)


ACTIONS=BASE+["phase09_real_models","phase10_full_commands","phase10_rpl_train","phase10_rpl_progress",
              "phase10_rpl_vision","phase10_rpl_bin","phase10_full_teacher","phase10_full_label",
              "phase10_full_batches","phase10_full_train","phase10_action_data","phase10_action_models"]
ACTION_INPUTS=INPUTS+["geekdele/so101-rpl-census/1","geekdele/so101-rpl-command-bank/1"]


def action_config():
    return dict(settings(),mode="scratch",seed=803,batch=128,lr=.0005,epochs=1,save_steps=100,
                flags=load(OUT/"census/census.json")["sha256"],command_bank=load(OUT/"command-bank/commands.json"))


def action_check(folder):
    create(folder,"action-check",action_config(),ACTIONS+["phase10_action_check"],ACTION_INPUTS,
           title="4개 행동 정책 · 관측과 동작 텐서 검사")


def actions(folder,guard=False):
    job="actions-guard" if guard else "actions-real"
    receipt=load(OUT/"action-check/actions.json")
    assert receipt["verified"] and receipt["mode"]=="scratch" and not receipt["optimizer_steps"]
    cfg=action_config()
    assert all(receipt["sources"][m]==sha256(module_text(job,m).encode()).hexdigest() for m in ACTIONS)
    assert all(r["windows"]==c["windows"] for r,c in zip(receipt["metrics"],cfg["command_bank"]["counts"],strict=True))
    create(folder,job,cfg,ACTIONS+(["phase10_resume_amp"] if guard else [])+["phase10_action_train","phase10_action_progress"],
           ACTION_INPUTS,gpu=True,title="실물 명령 학습 · BC, 지시 조건부 BC, ACT, Diffusion")
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]+="""

Full-Real 인식 실험을 저장한 후 별도 세션에서 실행한다. 목적지 인식 출력은 입력에 넣지 않는다.
과거 전체 시연 사전학습과 분리한 Train 연구용 초기화다. 네 정책이 한 번 읽은 실물 카메라와 6축 명령을 함께 사용한다.
물체 이동 성공 정답은 없고 그리퍼 닫힘·열림 사이 부분집합은 검증 통계용이다."""
    cells[-2]["source"]="""## 1 Epoch · 실물 행동 명령 생성
Train 1,921,919창, Validation 243,613창, Test 제외. 서로 다른 Loss 숫자로 모델 순위를 정하지 않는다.
100스텝마다 교대 저장한다. 설정 예산 9시간에서 부분 종료하면 Save Output 후 다음 세션에 연결한다.
같은 시연의 미래 명령은 정답으로만 사용한다. 출력 경로는 /kaggle/working/rpl_actions_real/ 이다."""
    cells[-1]["source"]="from phase10_action_progress import run\nrun(work,hours=9.0)"
    if guard:
        cells[-2]["source"]+="\n두 GPU의 수치 이상을 함께 검사해 같은 배치를 FP32로 한 번 재시도한다. 재시도 성공 직후 저장하며 FP32 이상은 즉시 중단한다."
    compile(cells[-1]["source"],job,"exec")
    save(path,book)


if __name__=="__main__":
    {"census":census,"consensus":quality,"command-bank":commands,"action-check":action_check,"actions-real":actions,
     "actions-guard":lambda p:actions(p,True),"full-check":lambda p:full(p,False),"full-real":full}[sys.argv[1]](Path(sys.argv[2]))
