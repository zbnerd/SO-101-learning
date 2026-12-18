"""Build a private, offline CPU notebook from the archived goal-viewer v1 template."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from phase09_payload_notebook import create, ROOT


def build(base, out, job):
    if job=="imitation":
        from phase09_adapt_notebook import prepare
        prepare(base,out,"efficiency")
    else:
        create(base, out, "decision", "eval", "payload-ridge")
    card = out / "kernel-metadata.json"
    meta = json.loads(card.read_text())
    path = out / meta["code_file"]
    nb = json.loads(path.read_text())
    evaluation = job in ("decisions","reference","imitation","correction","hybrid","attribution")
    name = "so101-phase10-" + (job if evaluation and job not in ("decisions","hybrid") else "observation")
    if job=="attribution":
        name = "so101-phase10-reference"
    meta.update(id="geekdele/"+name, title=name.replace("-", " ").title(), code_file=name+".ipynb")
    if job=="imitation":
        meta.update(id="geekdele/so101-phase09-adapt-pilot",title="SO101 Phase09 Adapt-Pilot",
                    code_file=path.name)
    residual_hash = None
    if job=="hybrid":
        gate = json.loads((ROOT/"results/phase10-residual-v1/v2_residual_gate.json").read_text())
        if gate["eligible"]:
            assert gate["eligible"]=="R" and not gate["unsafe"] and gate["exact_train"] and gate["exact_model"]
            residual_hash = gate["weights_sha256"]
    if job == "correction" or residual_hash:
        meta["kernel_sources"].append("geekdele/so101-phase10-residual")
    if job == "decisions":
        meta["kernel_sources"].append("geekdele/so101-phase09-adapt-pilot")
    cells = nb["cells"]
    prefix = cells[-1]["source"]+"\n" if job=="imitation" else ""
    cells[0]["source"] = "# Phase 10 · 관측 복구 및 실제 안전 검사 · " + job
    files = ["phase10_env.py", "phase10_bench.py"]
    if job != "bench":
        files.extend(["phase10_reward.py", "phase10_reward.json", "phase10_ppo.py"])
    if evaluation:
        files.extend(["phase10_test.py", "phase10_regression.json"])
    if job == "decisions":
        files.extend(["phase09_adapt.py","phase09_adapt_roll.py"])
    if job in ("decisions","hybrid","attribution"):
        files.append("phase10_policy.py")
        import csv, io
        with (ROOT/"results/phase10-observation-v1/options.csv").open() as f:
            reader = csv.DictReader(f)
            buf = io.StringIO()
            writer = csv.DictWriter(buf,reader.fieldnames,lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in reader if r["split"]=="train")
        cell = deepcopy(cells[-2])
        import zlib, base64
        encoded = base64.b64encode(zlib.compress(buf.getvalue().encode(),9)).decode()
        cell["source"] = ("import zlib,base64\n(work/'option_train.csv').write_bytes("
                          f"zlib.decompress(base64.b64decode({encoded!r})))")
        cells.insert(-1,cell)
    if job in ("correction","hybrid"):
        files.extend(["phase10_residual.py","phase10_residual_spec.py"])
    if residual_hash:
        cell = deepcopy(cells[-2])
        cell["source"] = "%%writefile /kaggle/temp/so101_full/phase10_eligible.txt\n"+residual_hash
        cells.insert(-1,cell)
    for filename in files:
        cell = deepcopy(cells[-2])
        cell["source"] = ("%%writefile /kaggle/temp/so101_full/" + filename + "\n"
                          + (ROOT / "research" / filename).read_text())
        cells.insert(-1, cell)
    entry = "test" if evaluation else "bench" if job=="bench" else "ppo"
    cells[-1]["source"] = prefix + ("import os\nfor k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',"
                           "'LP_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'\n"
                           f"subprocess.run([sys.executable,'-u','phase10_{entry}.py','{job}'],cwd=work,check=True)")
    path.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
