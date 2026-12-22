"""Prepare the post-training CPU check and further user-run transfer controls."""
from pathlib import Path
import sys
from phase10_rpl_live import OUT,load,create,IO,VISION_INPUTS,YOLO,SETUP,digest

PAIRED=["screen_common_%03d_1"%p for p in (25,50,75,90)]


def receipt(folder):
    data=OUT/"mix-screen-v2"
    progress={p.parent.name[4:]:digest(p) for p in sorted(data.glob("rpl_screen_*/progress.json"))}
    assert len(progress)==26 and set(PAIRED)<=progress.keys()
    cfg=dict(version=2,progress=progress,paired=PAIRED,review=load(OUT/"real-labels/quality.json")["review"],
             bank=load(OUT/"mix-bank/bank_info.json")["manifest"])
    inputs=VISION_INPUTS+["geekdele/so101-rpl-"+x for x in ("mix-screen/2","real-labels/1","mix-bank/1")]
    create(folder,"mix-screen-audit",cfg,IO+["phase10_rpl_field","phase10_full_shift","phase10_rpl_receipt",
                                          "phase10_mix_receipt"],inputs,YOLO,setup=SETUP,
           title="혼합 선별 저장본 26개 검사 · 실물 검토 패널과 동일 장면 대조")


def horizon(folder):
    from phase10_full_book import ACTIONS,ACTION_INPUTS,action_config
    from phase10_full_saved import verify
    proof=load(OUT/"actions-guard-receipt-v2/full_receipt.json")
    assert proof["verified"] and proof["version"]==2
    check=verify("actions-guard",OUT/"actions-guard-v2")
    cfg=dict(action_config(),exports=proof["sha256"],signature=check["signature"])
    create(folder,"actions-horizon",cfg,ACTIONS+["phase10_actions_horizon"],
           ACTION_INPUTS+["geekdele/so101-rpl-actions-guard/2"],
           title="동일 검증창 유지 기준선과 437시연 표본의 실제 8시점 명령 오차")


def repeats(folder):
    from phase10_rpl_live import MODULES,save
    from phase10_screen_saved import audit
    _,records=audit()
    proof=load(OUT/"mix-screen-audit/mix_receipt.json")
    assert proof["verified"] and proof["version"]==2 and records.keys()==proof["models"].keys()
    assert all(digest(OUT/"mix-screen-v2"/("rpl_"+tag)/"progress.json")==expected
               for tag,expected in proof["config"]["progress"].items())
    cfg=load(OUT/"mix-inputs/inputs.json")["config"]
    cfg.update(repeat=True,screen_sha256=digest(OUT/"mix-screen-audit/mix_receipt.json"))
    modules=MODULES+["phase10_full_protocol","phase10_mix_data","phase10_resume_amp",
                     "phase10_rpl_train","phase10_rpl_progress"]
    inputs=load(OUT/"mix-screen/run.json")["inputs"]
    create(folder,"mix-repeat",cfg,modules,inputs,YOLO,gpu=True,setup=SETUP,
           title="목적지 분할 · 선별 조건과 대조군 8개 × 두 신규 시드")
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]+="""

시드 804와 805에서 각각 공통 초기화의 실물 25·50·75·90%와 Full 초기화의 25·50·75%를 무작위화 합성 영상과 섞는다.
공통 초기화 실물 50%와 기본 합성 영상 조합을 대조군으로 둔다. 각 설정은 독립적으로 초기화하고 2,000장, 125스텝으로 고정한다.
한 시드 안에서 실물 표본과 합성 장면을 짝짓고 시드 간에는 추출과 셔플도 달라진다. 검증 1,175장은 고정한다.
저장 경로 /kaggle/working/rpl_screen_*_s804/ 및 *_s805/. Test와 로봇 명령은 사용하지 않는다."""
    cells[-1]["source"]="""from phase10_rpl_progress import run
from phase10_mix_data import repeats
cmd=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2','phase10_rpl_train.py']
screen=None
plan=list(repeats())
assert len(plan)==len({s['kind'] for s in plan})==16
for i,spec in enumerate(plan):
    stage=dict(config,**spec,offset=i*125,all_steps=125*len(plan),
               sequence=f"{i+1}/{len(plan)} · 이후 {len(plan)-i-1}개 · {spec['kind']}")
    (work/'rpl.json').write_text(json.dumps(stage))
    screen=run(work,cmd,stage,screen)
print("16개 조건 완료 · Save Version → Quick Save → Save Output")"""
    compile(cells[-1]["source"],"mix-repeat","exec")
    save(path,book)


if __name__=="__main__":
    {"mix-screen-audit":receipt,"actions-horizon":horizon,"mix-repeat":repeats}[sys.argv[1]](Path(sys.argv[2]))
