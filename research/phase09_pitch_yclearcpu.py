"""Append a read-only, post-execution geometry study only to the development notebook."""
from pathlib import Path
import json
import sys
from phase09_pitch_ycpu import OUT, OLD, R, load, read, digest
from phase09_pitch_cpu import write


def cases():
    proposals=read(OUT/"y-probe/blind.csv")
    options={(r["seed"],r["scene"],r["candidate"]):r for r in proposals}
    by_seed={}
    for path in sorted(OLD.glob("final-*/trials.csv")):
        turn={r["track"]:r for r in read(path.with_name("looks.csv")) if r["status"].startswith("blind_")}
        for row in read(path):
            if row["policy"]!="E" or row["reason"] not in ("blind_zone","blind_sweep"):
                continue
            look=turn[row["track"]]
            candidate="yaw_"+format(float(look["angle"]),"+g")
            witness=options[row["seed"],row["scene"],candidate]
            assert witness["gate"]==row["reason"]
            assert abs(float(witness["gap_mm"])-float(look["min_mm"]))<1e-4
            by_seed[row["seed"]]=(witness,"9s E")
    assert len(by_seed)==45
    for r in proposals:
        if r["legacy_first"]=="1" and r["seed"] not in by_seed:
            by_seed[r["seed"]]=(r,"development")
    return [dict(seed=x["seed"],scene=x["scene"],group=x["group"],source=source,candidate=x["candidate"],
            gate=x["gate"],fused=x["fused_status"],inspected_q=x["inspected_q"],prior_mm=x["actual_mm"],
            gap_mm=x["gap_mm"],obb_mm=x["obb_gap_mm"],teacher_obb_mm=x["teacher_bin_obb_mm"])
            for x,source in by_seed.values()]


def append(folder):
    metadata=load(folder/"kernel-metadata.json")
    assert metadata["id"]=="geekdele/so101-pitch-y-dev"
    file=folder/metadata["code_file"]
    book=load(file)
    assert "phase09_pitch_yroll.py" in book["cells"][-1]["source"]
    fixtures=OUT/"clearance_cases.csv"
    write(fixtures,cases())
    # Both the source and fixtures are written only after the controller process has exited.
    def cell(text):
        return dict(cell_type="code",metadata={},source=text,outputs=[],execution_count=None)
    for p in (fixtures,R/"phase09_pitch_yclear.py"):
        book["cells"].append(cell("%%writefile /kaggle/temp/so101_full/"+p.name+"\n"+p.read_text()))
    book["cells"].append(cell("subprocess.run([sys.executable,'-u','phase09_pitch_yclear.py'],cwd=work,check=True)"))
    file.write_text(json.dumps(book,ensure_ascii=False,separators=(",",":")))
    print(digest(fixtures),file.stat().st_size)


if __name__=="__main__":
    append(Path(sys.argv[1]))
