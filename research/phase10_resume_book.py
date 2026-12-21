"""Private CPU receipt and manual T4 x2 recovery from the frozen Full-Real v2."""
import json
import sys
from pathlib import Path
from phase10_full_saved import identity,config
from phase10_full_book import OUT,R,create,digest,load,save,FULL_MODULES,SETUP,YOLO,TEACHER_INPUTS

PARENT="geekdele/so101-rpl-full-real/2"
BASE=OUT/"full-real-v2"


def audit(folder):
    p=load(BASE/"progress.json")
    assert p["step"]==16200 and not p["completed"]
    spec=dict(config=identity(config("full-real")),signature=p["signature"],progress=digest(BASE/"progress.json"))
    create(folder,"resume-audit",spec,["phase10_rpl_receipt","phase10_resume_audit"],[PARENT],
           title="Full-Real v2 · 라벨 289쌍과 재개 파일 2개 읽기 전용 확인")


def continuation(folder):
    p=load(BASE/"progress.json")
    receipt=load(OUT/"resume-audit/audit.json")
    assert receipt["verified"] and receipt["signature"]==p["signature"]
    assert [r["step"] for r in receipt["slots"]]==[16000,16200]
    spec=dict(original=config("full-real"),receipt=receipt,progress=digest(BASE/"progress.json"),parent=PARENT)
    inputs=[k for k in TEACHER_INPUTS if "sim2real" not in k]+["geekdele/so101-rpl-census/1",PARENT]
    modules=FULL_MODULES+["phase10_resume_amp","phase10_resume_stage"]
    create(folder,"full-continue",spec,modules,inputs,YOLO,gpu=True,setup=SETUP,
           title="실물 목적지 통 분할 · Step 16,200 이후 복구")
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]="""# SO-101 · Full-Real v2 이어서 학습
비공개 T4 두 장, 인터넷 꺼짐. 기존 v2 Output을 연결한 상태에서 Run All을 누른다.
라벨 289개를 검증하고 저장된 Step 16,200 다음 배치부터 이어간다. 기존 라벨 생성과 이전 학습은 반복하지 않는다.
첫 화면의 자동 라벨 단계는 저장본 복사와 해시 대조다. 재시도 시 두 GPU가 같은 배치를 FP32로 다시 계산한다."""
    cells[-2]["source"]="""## 학습과 저장
기존 학습률과 데이터 순서를 유지하고 재개 시 AMP 스케일을 최대 64로 조정한다. 16,400까지 25스텝, 이후 200스텝마다 두 슬롯에 교대로 저장한다.
완료 또는 부분 저장 시 Save Version → Quick Save → Advanced Settings → Save Output으로 저장한다.
새 세션에서는 기존 Full-Real v2를 유지하고 이 복구본의 최신 Output도 추가한다. 출력은 /kaggle/working/rpl_full_real/ 에 있다."""
    cells[-1]["source"]="""from phase10_resume_stage import stage
from phase10_full_progress import run
parent=stage(work,config)
run(work,parent,hours=9.0)"""
    compile(cells[-1]["source"],"full-continue","exec")
    save(path,book)


def blind(folder):
    from phase10_full_book import INPUTS,settings,BASE as common
    receipt=load(OUT/"resume-audit/audit.json")
    p=load(BASE/"progress.json")
    assert receipt["signature"]==p["signature"] and receipt["verified"] and receipt["blocks"]==289
    spec=dict(settings(),teacher_job=identity(config("full-real")),seed=803,per_group=48,
              run=p["signature"],partial_progress=digest(BASE/"progress.json"))
    create(folder,"review-parent",spec,common+["phase10_full_teacher","phase10_full_review"],
           INPUTS+[PARENT],title="Full-Real v2 · 자동 라벨 검수 표본 · 학습과 별도")


if __name__=="__main__":
    {"resume-audit":audit,"full-continue":continuation,"review-parent":blind}[sys.argv[1]](Path(sys.argv[2]))
