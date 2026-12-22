"""Assemble private CPU checks and a separate user-started negative control."""
from pathlib import Path
import sys
from phase10_rpl_live import OUT,load,create,MODULES,IO,VISION_INPUTS,YOLO,SETUP,digest,save

CORE=MODULES+["phase10_full_protocol","phase10_mix_data","phase10_mix_negative"]
INPUTS=VISION_INPUTS+["geekdele/so101-rpl-"+s for s in ("mix-select/1","mix-bank/1","mix-absent/1")]


def weights():
    models={}
    for seed in (803,804,805):
        tag="screen_common_025_1"+("" if seed==803 else "_s"+str(seed))
        proof=load(OUT/("mix-screen-audit" if seed==803 else f"repeat-{seed}")/"mix_receipt.json")
        assert proof["verified"]
        models[tag]=proof["models"][tag]["sha256"]["final.pt"]
    return models


def mine(folder):
    cfg=load(OUT/"mix-inputs/inputs.json")["config"]
    bank=load(OUT/"mix-absent/absent_info.json")
    assert bank["bank"]==cfg["bank"] and bank["train"]==bank["unique"]==2000 and bank["validation"]==0
    cfg.update(absent=bank["manifest"],miner=weights()["screen_common_025_1"])
    create(folder,"mix-mine",cfg,CORE+["phase10_mix_mine"],INPUTS+["geekdele/so101-rpl-mix-screen/2"],
           YOLO,setup=SETUP,title="Train에서 통을 제거한 장면의 오경보와 학습 입력 확인")


def recheck(folder):
    import base64
    raw=OUT/"mix-mine/negative_scores.csv"
    expected=load(raw.parent/"run.json")["collected"][raw.name]
    assert digest(raw)==expected=="c6f1674043bf760aff750d89edc03ae81eda6491d016c37e02c51f0f1b593c30"
    cfg=load(OUT/"mix-inputs/inputs.json")["config"]
    cfg.update(absent=load(OUT/"mix-absent/absent_info.json")["manifest"],
               miner=weights()["screen_common_025_1"],recovered=expected)
    setup=SETUP+"\nimport base64\nPath('/kaggle/working/negative_scores.csv').write_bytes(base64.b64decode("+repr(base64.b64encode(raw.read_bytes()))+"))"
    create(folder,"mix-neg-check",cfg,CORE+["phase10_mix_mine"],INPUTS,YOLO,setup=setup,
           title="저장된 Train 점수 2,000건 대조 및 혼합 배치 입력 검사")


def panel(folder):
    info=load(OUT/"mix-panel/panel_info.json")
    assert info["rows"]==240 and info["allocation"]==digest(OUT/"mix-panel.json")
    control=load(OUT/"full-shift/shift.json")["config"]["sha256"]["E"]
    cfg=dict(weights=dict(E=control,**weights()),panel=info["manifest"],freeze=info["allocation"])
    inputs=VISION_INPUTS+["geekdele/so101-rpl-"+s for s in ("mix-panel/1","sim2real/2","mix-screen/2","mix-repeat/2")]
    create(folder,"mix-vote",cfg,IO+["phase10_rpl_field","phase10_mix_vote"],inputs,YOLO,setup=SETUP,
           title="새 120쌍에서 동결한 통 검출 합의 규칙과 파일럿 E 대조")


def negative(folder):
    check=load(OUT/"mix-neg-check/mining.json")
    assert check["verified"] and not check["optimizer_steps"] and not check["commands"]
    assert len(check["plans"])==6 and all(x["max_per_rank_batch"]<8 for x in check["plans"])
    cfg=check["config"]
    assert cfg.pop("recovered")==cfg["scores"]
    assert cfg["absent"]==load(OUT/"mix-absent/absent_info.json")["manifest"]
    assert cfg["miner"]==weights()["screen_common_025_1"]
    modules=CORE+["phase10_resume_amp","phase10_rpl_train","phase10_rpl_progress"]
    sources=cfg["sources"]
    create(folder,"mix-negative",cfg,modules,INPUTS+["geekdele/so101-rpl-mix-neg-check/1"],YOLO,gpu=True,setup=SETUP,
           title="통 부재 학습 대조 · 무작위 선택과 오경보 우선 선택")
    assert all(sources[k]==cfg["sources"][k] for k in CORE)
    path=folder/load(folder/"kernel-metadata.json")["code_file"]
    book=load(path)
    cells=book["cells"]
    cells[0]["source"]+="""

실물 500장, 무작위화 합성 통 포함 1,350장, 통 제거 150장. 125스텝씩 두 조건과 세 시드를 비교한다.
기존 통 포함 기준선은 재학습하지 않는다. 비교하는 두 조건의 양성 장면과 음성 삽입 위치는 같다.
기존 Validation 1,175장으로 검증한다. 새 확인 장면 및 실물 Test를 연결하지 않는다.
저장 경로는 /kaggle/working/rpl_negative_{random,hard}_s{803,804,805}/ 이다."""
    cells[-1]["source"]="""from phase10_rpl_progress import run
from phase10_mix_negative import trials
cmd=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nproc_per_node=2','phase10_rpl_train.py']
screen=None
plan=list(trials())
assert len(plan)==len({s['kind'] for s in plan})==6
for i,spec in enumerate(plan):
    stage=dict(config,**spec,offset=i*125,all_steps=125*len(plan),
               sequence=f"{i+1}/6 · 이후 {len(plan)-i-1}개 · {spec['kind']}")
    (work/'rpl.json').write_text(json.dumps(stage))
    screen=run(work,cmd,stage,screen)
print("6개 조건 완료 · Save Version → Quick Save → Advanced Settings → Save Output")"""
    compile(cells[-1]["source"],"mix-negative","exec")
    save(path,book)


if __name__=="__main__":
    {"mix-mine":mine,"mix-neg-check":recheck,"mix-vote":panel,"mix-negative":negative}[sys.argv[1]](Path(sys.argv[2]))
