"""Phase 10. Build new Kaggle notebooks only. Never submit from this module."""
from pathlib import Path
import base64
import json
import sys
from phase09_pitch_ycpu import CORE, compact, fresh, notebook, save, load, digest, R, ROOT, OLD
from phase09_pitch_cpu import rename

BASE="7fb659dace9dbe69e7fddcde5eac68f0c1582510"
OUT=ROOT/"results/phase10-rpl-v1"
PREVIOUS=ROOT/"results/phase09-redesign-v1"
FIG=ROOT/"figures/phase10/rpl"


def allocation(job, first, n, val):
    path=OUT/(job+".json")
    if not path.exists():
        if not 0<val<n or n%2 or val%2:
            raise ValueError("balance each group and destination type")
        rows=fresh(first,n)
        if job=="bridge":
            from phase10_rpl_bridge import make, fingerprint
            import csv
            for row in rows:
                row.update(scene=fingerprint(make(row["seed"])),group="bridge")
            scenes={r["scene"] for r in rows}
            assert len(scenes)==len(rows)
            for p in (ROOT/"results").rglob("*.csv"):
                with p.open() as stream:
                    records=csv.reader(stream)
                    header=next(records,[])
                    if "scene" in header:
                        j=header.index("scene")
                        assert not any(len(r)>j and r[j] in scenes for r in records)
        for i,row in enumerate(rows):
            row["split"]="train" if i//4<n-val else "validation"
            if job=="bridge":
                row["split"]="validation" if i%4==3 else "train"
        other=[x for p in (PREVIOUS/"freeze.json",OUT/"episodes.json",OUT/"masks.json") if p.exists()
               for data in load(p)["jobs"].values() for x in data]
        for key in ("seed","scene"):
            assert not {x[key] for x in rows}&{x[key] for x in other}
        save(path,dict(base=BASE,freeze=digest(PREVIOUS/"freeze.json"),jobs={job:rows},labels=list("AG"),
                       eligibility={k:{"pass":True} for k in "AG"},hz=[600,30],limit=30,
                       purpose="paired demonstrations" if job!="masks" else "stationary RGB-D masks",
                       version=1))
    return path


def cpu(base, folder, job):
    import shutil
    root=folder.parent/("config-"+job)
    root.mkdir(parents=True,exist_ok=True)
    if job=="episodes":
        path=allocation(job,4201000,6,2)
        script="phase09_pitch_yroll"
    elif job=="masks":
        path=allocation(job,4211000,60,12)
        script="phase10_rpl_masks"
    elif job=="mix-panel":
        path=OUT/"mix-panel.json"
        if not path.exists():
            items=fresh(4361000,30)
            prior=[r for file in OUT.glob("*.json") if "jobs" in load(file)
                   for rows in load(file)["jobs"].values() for r in rows]
            for key in ("seed","scene"):
                assert not {x[key] for x in items}&{x[key] for x in prior}
            save(path,dict(base=BASE,jobs={job:items},purpose="static confirmation only",confidence=.25,iou=.5,
                           vote="at least 2 detections then top confidence, ties in ascending seed order",
                           seeds=[803,804,805],condition="screen_common_025_1",control="E",
                           comparison="paired hits and absent alarms, no model selection",version=1))
        script="phase10_mix_panel"
    elif job=="mix-absent":
        path=OUT/"mix-bank.json"
        script="phase10_mix_absent"
    elif job=="mix-bank":
        path=OUT/"mix-bank.json"
        if not path.exists():
            items=fresh(4311000,560)
            for i,row in enumerate(items):
                row["split"]="train" if i//4<500 else "validation"
            other=[r for p in OUT.glob("*.json") if "jobs" in load(p)
                   for group in load(p)["jobs"].values() for r in group]
            for key in ("seed","scene"):
                assert not {r[key] for r in items}&{r[key] for r in other}
            save(path,dict(base=BASE,jobs={job:items},purpose="paired render training and validation only",version=1))
        script="phase10_mix_bank"
    elif job=="domain":
        path=OUT/"domain.json"
        if not path.exists():
            info=load(OUT/"real-views/sample.json")["stats"]["train"]
            save(path,dict(base=BASE,jobs={job:fresh(4251000,4)},input=info["sha256"],count=info["overhead"],
                           purpose="static sensor distribution and cloned model check only",version=1))
        script="phase10_rpl_domain"
    elif job=="cross":
        path=OUT/"cross.json"
        if not path.exists():
            items=fresh(4241000,30)
            for row in items:
                row.update(split="test")
            save(path,dict(base=BASE,jobs={job:items},purpose="held-out paired real-to-sim RGB test",
                           confidence=.25,mask_iou=.5,version=1))
        script="phase10_rpl_cross"
    elif job in ("depth","fusion"):
        path=OUT/"masks.json"
        save(root/"mask_index.json",dict(index=digest(OUT/"masks/masks.csv")))
        script="phase10_rpl_"+job
    elif job=="bridge":
        path=allocation(job,4221000,4,2)
        script="phase10_rpl_bridge"
    else:
        raise KeyError(job)
    config=root/"allocation.json"
    shutil.copyfile(path,config)
    provenance=root/"records.json"
    save(provenance,dict(commit=BASE,source={"allocation.json":digest(config)},
                         environment=load(OLD/"records.json")["environment"]))
    files=[R/f"phase09_{s}.py" for s in CORE]+[config,provenance]
    if job=="bridge":
        files.append(R/"phase09_pitch_yroll.py")
    if job in ("depth","fusion"):
        files.append(root/"mask_index.json")
    if job=="fusion":
        files.append(R/"phase10_rpl_depth.py")
    inputs=["geekdele/so101-rpl-masks/3"] if job in ("depth","fusion") else []
    if job=="domain":
        inputs.append("geekdele/so101-rpl-real-views/3")
    if job=="mix-panel":
        files.append(R/"phase10_mix_bank.py")
    if job=="mix-absent":
        files.extend([R/"phase10_mix_bank.py",OUT/"mix-bank/bank_info.json"])
        inputs.append("geekdele/so101-rpl-mix-bank/1")
    notebook(base,folder,job,script,files,inputs)
    rename(folder,job)
    m=folder/"kernel-metadata.json"
    meta=load(m)
    old=folder/meta["code_file"]
    book=load(old)
    compact(book)
    slug="so101-rpl-"+job
    meta.update(id="geekdele/"+slug,title="SO101 RPL "+job.title(),code_file=slug+".ipynb")
    book["cells"][0]["source"]="# Phase 10.4 · "+job+"\n새 학습·검증 장면의 독립 기록. 시뮬레이터 정답은 교사와 사후 채점에만 사용한다."
    if job=="mix-panel":
        book["cells"][0]["source"]="# Phase 10.2 · 통 검출 확인\n새 무작위화 120쌍을 정적 인식 비교 전용으로 격리한다."
    if job=="mix-absent":
        book["cells"][0]["source"]="# Phase 10.2 · Train 음성 대조\n기존 무작위화 Train 2,000개 장면에서 통만 제외한다. 검증과 Test는 학습에 쓰지 않는다."
    if job=="cross":
        book["cells"][0]["source"]="# Phase 10.2 · 실물 → MuJoCo\n목적지 유무 120쌍. 학습과 모델 선택에서 제외한 정적 시험이다."
    save(m,meta)
    dest=folder/meta["code_file"]
    dest.write_text(json.dumps(book,ensure_ascii=False))
    old.unlink()
    print(dest,dest.stat().st_size)


if __name__=="__main__":
    cpu(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
