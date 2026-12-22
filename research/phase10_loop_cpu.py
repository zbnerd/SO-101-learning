"""Private CPU notebook assembly. The 4-way protocol is independent of the policy grid."""
from collections import Counter
from pathlib import Path
import json
import re
import sys
from phase10_rpl_notebook import CORE, R, ROOT, OLD, OUT as RPL, compact, notebook, rename, fresh, load, save, digest
from phase10_rpl_live import MODULES, VISION_INPUTS, YOLO
from phase09_pitch_cpu import read
from phase09_pitch_freeze import unsafe
from phase09_pair_protocol import JOBS

BASE = "3b4f5fb60e75893d3b28b2488c6a4f3778386ab0"
OUT = ROOT/"results/phase10-loop-v1"
FIG = ROOT/"figures/phase10/loop"
WEIGHTS = "geekdele/so101-rpl-whole-resume/2"
LIB = [R/f"phase09_{s}.py" for s in CORE]+[R/f"{s}.py" for s in MODULES+["phase10_loop_sensor"]]
DEV = OUT/"development.json"
FINAL = OUT/"freeze.json"


def sources():
    paths = set(LIB + [R/"phase10_loop_roll.py"]) | set(R.glob("phase09_*.py"))
    return {p.name: digest(p) for p in sorted(paths) if p.name != "phase09_pitch_ycpu.py"}


def unique(rows):
    # fresh() already checks the historical CSV corpus and reserved seeds. Also reject
    # JSON-only allocations including the downstream integration reservation.
    assert len({x["scene"] for x in rows}) == len({x["seed"] for x in rows}) == len(rows)
    pattern = re.compile(rb'(?<!\d)(?:'+b'|'.join(str(x["seed"]).encode() for x in rows)+rb')(?!\d)|'+
                         b'|'.join(x["scene"].encode() for x in rows))
    for folder in (ROOT/"results").glob("phase*"):
        for p in folder.glob("*.json"):
            if p == FINAL:
                continue
            if pattern.search(p.read_bytes()):
                raise ValueError(p)


def development():
    if DEV.exists():
        raise FileExistsError(DEV)
    receipt = load(RPL/"whole-verify/whole_receipt.json")
    assert receipt["verified"] and receipt["sha256"]["best.pt"] == receipt["sha256"]["final.pt"]
    rows = [dict(r, split="validation") for r in fresh(4511000, 2)]
    unique(rows)
    save(DEV, dict(base=BASE, sources=sources(), weight=receipt["sha256"]["final.pt"],
         signature=receipt["config"]["signature"], source=WEIGHTS, labels=list("ABCD"),
         jobs={"loop-dev": rows}, neg_start=4515000, confidence=.25, hz=[600, 30], deadline=30,
         control=dict(A="9y A", B="9y G", C="A+Whole", D="B+Whole"),
         criteria=dict(risk=0, danger=0, min_complete=1, negatives=14), train=False,
         contrasts=["AC", "BD"], primary="complete", strict="strict_complete"))


def freeze():
    if FINAL.exists():
        raise FileExistsError(FINAL)
    spec = load(DEV)
    assert spec["sources"] == sources()
    folder = OUT/"loop-dev"
    rows, controls = read(folder/"trials.csv"), read(folder/"safety.csv")
    assert len(rows) == 32 and len(controls) == 28
    eligibility = {}
    for key in spec["labels"]:
        group = [r for r in rows if r["policy"] == key]
        gates = [r for r in controls if r["policy"] == key]
        assert Counter(x["group"] for x in group) == {k:2 for k in JOBS}
        assert len({r["case"] for r in gates}) == (14 if key in "CD" else 0)
        assert all(r["danger"] == r["issued"] == "0" for r in gates)
        ok = sum(int(r["complete"]) for r in group)
        assert ok and not any(unsafe(r) for r in group)
        eligibility[key] = dict(complete=ok, controls=len(gates), risk=0)
    items = fresh(4521000, 30)
    unique(items)
    jobs = {}
    for i, c in enumerate("abc"):
        part = [x for j, x in enumerate(items) if (j//8)%3 == i]
        assert Counter((x["group"],x["seed"]%2) for x in part) == {(g,v):5 for g in JOBS for v in range(2)}
        jobs["loop-"+c] = part
    peak = max(int(x["size"]) for x in read(folder/"receipts.csv"))*160
    assert peak < 12_000_000_000
    spec.update(jobs=jobs, eligibility=eligibility, development=digest(DEV),
                visual=digest(R/"phase10_loop_visual.py"), paired_appearance=True,
                peak_block_bytes=peak, proof={n:digest(folder/n) for n in ("trials.csv","safety.csv","observations.csv")})
    save(FINAL, spec)


def build(base, folder, job):
    path = DEV if job in ("loop-dev","loop-proof") else FINAL
    spec = load(path)
    assert spec["sources"] == sources() and (job in spec["jobs"] or job in ("loop-visual", "loop-audit", "loop-proof"))
    config = folder.parent/("config-"+job)/"allocation.json"
    save(config, spec)
    assert digest(config) == digest(path)
    provenance = config.with_name("records.json")
    save(provenance, dict(commit=BASE, source={"allocation.json":digest(config)},
                          environment=load(OLD/"records.json")["environment"]))
    script = "phase10_loop_roll"
    extra = []
    inputs = VISION_INPUTS+[WEIGHTS]
    if job == "loop-visual":
        script = "phase10_loop_visual"
        # v1 stopped in the scorer on its first triple. Allow only the tuple destructuring fix.
        from hashlib import sha256
        code = (R/(script+".py")).read_bytes()
        v1 = code.replace(b"pixels, _, hidden = labels", b"pixels, hidden = labels")
        assert spec["visual"] == sha256(v1).hexdigest()
        save(OUT/"visual-repair.json", dict(version=2, original=spec["visual"], freeze=digest(path),
             corrected=sha256(code).hexdigest(), excluded=1, dispatch=False,
             error="frame_truth returns visible mask, unobstructed mask, hidden fraction"))
    if job in ("loop-proof", "loop-audit"):
        script = "phase10_loop_audit"
        extra = [R/"phase09_gates_axes.py", R/"phase09_pitch_review.py"]
        if job == "loop-audit":
            extra.append(R/"phase09_pitch_yclear.py")
        inputs = ["geekdele/so101-rpl-"+key+"/1" for key in spec["jobs"]]
        proof = config.with_name("proof.json")
        save(proof, {k:load(OUT/k/"run.json")["sha256"] for k in spec["jobs"]})
        extra.append(proof)
    notebook(base, folder, job, script, [*LIB, *extra, config, provenance], inputs)
    rename(folder, job)
    meta = folder/"kernel-metadata.json"
    info = load(meta)
    old = folder/info["code_file"]
    book = load(old)
    compact(book)
    slug = "so101-rpl-"+job
    info.update(id="geekdele/"+slug, title="SO101 RPL "+job.title(), code_file=slug+".ipynb", model_sources=[] if job=="loop-audit" else YOLO)
    info["kernel_sources"] = [s for s in info["kernel_sources"] if "4367-offline" not in s]
    assert info["is_private"] and not info["enable_gpu"] and not info["enable_internet"]
    book["cells"][0]["source"] = "# Phase 10.2 · "+job+"\n동일 배치에서 동결 목적지 분할의 폐루프 기여도를 검증한다."
    save(meta, info)
    target = folder/info["code_file"]
    target.write_text(json.dumps(book, ensure_ascii=False, separators=(",",":")))
    old.unlink()
    print(target, target.stat().st_size)


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        development()
    elif sys.argv[1] == "freeze":
        freeze()
    else:
        build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
