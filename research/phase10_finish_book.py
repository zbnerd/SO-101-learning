"""Private CPU comparisons and manual two-T4 ratio screening after a verified real run."""
from pathlib import Path
import sys
from phase10_rpl_live import OUT,load,create,IO,VISION_INPUTS,YOLO,SETUP


def shift(folder,twins=False):
    weights=load(OUT/"field-v2/field.json")["sha256"]
    receipt=load(OUT/"full-continue-receipt-v2/full_receipt.json")
    assert receipt["verified"] and receipt["job"]=="full-continue" and receipt["version"]==2
    cfg=dict(review=load(OUT/"real-labels/quality.json")["review"],
             bank=load(OUT/"mix-bank/bank_info.json")["manifest"],
             sha256=dict(B=weights["B"],E=weights["E"],Full=receipt["sha256"]["final.pt"]))
    inputs=VISION_INPUTS+["geekdele/so101-rpl-"+x for x in
                          ("real-labels/1","sim2real/2","full-continue/2","mix-bank/1")]
    if twins:
        inputs=[k for k in inputs if "sim2real" not in k]
        create(folder,"full-twins",cfg,IO+["phase10_rpl_field","phase10_full_shift","phase10_full_twins"],
               inputs,YOLO,setup=SETUP,title="Full · 부재 대조 마스크와 하위 후보 위치 진단")
        return
    create(folder,"full-shift",cfg,IO+["phase10_rpl_field","phase10_full_shift"],inputs,YOLO,
           setup=SETUP,title="실물 전수 학습 후 개발 대조 · B, E, Full · 통 부재와 시각 무작위화")


def select(folder):
    from phase10_full_book import settings,INPUTS,BASE,digest
    receipt=load(OUT/"full-continue-receipt-v2/full_receipt.json")
    assert receipt["verified"] and receipt["version"]==2
    cfg=dict(settings(),seed=803,inventory=digest(OUT/"full-real-v2/inventory.json"),
             bank=load(OUT/"mix-bank/bank_info.json")["manifest"])
    inputs=INPUTS+["geekdele/so101-rpl-full-continue/2","geekdele/so101-rpl-mix-bank/1"]
    create(folder,"mix-select",cfg,BASE+["phase10_full_protocol","phase10_mix_select"],inputs,
           title="혼합 비율 선별용 상단 RGB · 적격 시연마다 한 장 · Test 제외")


def screen(folder,gpu=False):
    from phase10_rpl_live import MODULES
    from hashlib import sha256
    from phase10_full_book import module_text,save
    receipt=load(OUT/"full-continue-receipt-v2/full_receipt.json")
    data=load(OUT/"mix-select/screen.json")
    assert (data["train"],data["validation"],data["test"],data["paired_scenes"])==(2084,215,0,2000)
    assert receipt["verified"] and data["config"]["bank"]==load(OUT/"mix-bank/bank_info.json")["manifest"]
    cfg=dict(seed=803,index=data["archive"],bank=data["config"]["bank"],full=receipt["sha256"]["final.pt"],
             lr=.0005,epochs=1,batch=16,train=2000,validation=1175,loss=["box","mask","cls","dfl"])
    modules=MODULES+["phase10_full_protocol","phase10_mix_data"]
    inputs=VISION_INPUTS+["geekdele/so101-rpl-"+x for x in ("mix-select/1","mix-bank/1","full-continue/2")]
    if not gpu:
        create(folder,"mix-inputs",cfg,modules+["phase10_mix_check"],inputs,YOLO,setup=SETUP,
               title="실물과 합성 혼합 · 입력, 초기 가중치와 통 부재 대조 검사")
        return

    proof=load(OUT/"mix-inputs/inputs.json")
    assert proof["verified"] and not proof["optimizer_steps"]
    assert cfg=={k:v for k,v in proof["config"].items() if k!="sources"}
    assert all(sha256(module_text("mix-screen",m).encode()).hexdigest()==proof["config"]["sources"][m] for m in modules)
    modules+=["phase10_resume_amp","phase10_rpl_train","phase10_rpl_progress"]
    create(folder,"mix-screen",cfg,modules,inputs,YOLO,gpu=True,setup=SETUP,
           title="목적지 통 · 실물 비율과 시각 무작위화 26개 조건 비교")
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]+="""

7개 실물 비율과 기본·무작위화 MuJoCo 영상을 비교한다. 실물 100%는 초기화별 한 번이다.
common은 일반 사전학습, full은 Full-Continue v2 최종 가중치에서 각각 독립적으로 시작한다.
이전 조건에서 나온 가중치를 다음 조건에 넘기지 않는다. 모든 조건이 2,000장씩 125스텝을 사용한다.
검증은 실물 자동 라벨 215장과 기본·무작위화 통 존재/부재 960장이다. Test와 로봇 명령은 사용하지 않는다."""
    cells[-2]["source"]="""## 26개 조건 · 총 3,250스텝
출력은 조건별 /kaggle/working/rpl_screen_*/ 폴더에 따로 저장한다. 이미 마친 설정을 다시 학습하지 않는다.
부분 저장은 해당 세션의 모든 폴더를 Save Output으로 보관한 뒤 다음 세션에 Input으로 연결한다.
학습 단계의 ETA는 현재 조건 기준이다. 모델 비교는 도메인별로 기록한다."""
    cells[-1]["source"]="""from phase10_rpl_progress import run
from phase10_mix_data import trials
cmd=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2','phase10_rpl_train.py']
screen=None
plan=list(trials())
assert len(plan)==26 and len({r['kind'] for r in plan})==26
for i,spec in enumerate(plan):
    stage=dict(config,**spec,offset=i*125,all_steps=125*len(plan),
               sequence=f"{i+1}/{len(plan)} · 이후 {len(plan)-i-1}개 · {spec['kind']}")
    (work/'rpl.json').write_text(json.dumps(stage))
    screen=run(work,cmd,stage,screen)
print("26개 조건 완료 · Save Version → Quick Save → Advanced Settings → Save Output")"""
    compile(cells[-1]["source"],"mix-screen","exec")
    save(path,book)


if __name__=="__main__":
    {"full-shift":shift,"full-twins":lambda p:shift(p,True),"mix-select":select,"mix-inputs":screen,
     "mix-screen":lambda p:screen(p,True)}[sys.argv[1]](Path(sys.argv[2]))
