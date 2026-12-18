"""Build a private, offline CPU notebook from the archived goal-viewer v1 template."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from phase09_payload_notebook import create, ROOT


def build(base, out, job):
    create(base, out, "decision", "eval", "payload-ridge")
    card = out / "kernel-metadata.json"
    meta = json.loads(card.read_text())
    path = out / meta["code_file"]
    nb = json.loads(path.read_text())
    evaluation = job in ("decisions","reference","imitation","correction")
    name = "so101-phase10-" + (job if evaluation else "observation")
    meta.update(id="geekdele/"+name, title=name.replace("-", " ").title(), code_file=name+".ipynb")
    if job == "correction":
        meta["kernel_sources"].append("geekdele/so101-phase10-residual")
    if job == "decisions":
        meta["kernel_sources"].append("geekdele/so101-phase10-observation")
    cells = nb["cells"]
    cells[0]["source"] = "# Phase 10 · 관측 복구 및 실제 안전 검사 · " + job
    files = ["phase10_env.py", "phase10_bench.py"]
    if job != "bench":
        files.extend(["phase10_reward.py", "phase10_reward.json", "phase10_ppo.py"])
    if evaluation:
        files.extend(["phase10_test.py", "phase10_regression.json"])
    if job == "decisions":
        files.append("phase10_policy.py")
    if job == "correction":
        files.extend(["phase10_residual.py","phase10_residual_spec.py"])
    for filename in files:
        cell = deepcopy(cells[-2])
        cell["source"] = ("%%writefile /kaggle/temp/so101_full/" + filename + "\n"
                          + (ROOT / "research" / filename).read_text())
        cells.insert(-1, cell)
    entry = "test" if evaluation else "bench" if job=="bench" else "ppo"
    cells[-1]["source"] = ("import os\nfor k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',"
                           "'LP_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'\n"
                           f"subprocess.run([sys.executable,'-u','phase10_{entry}.py','{job}'],cwd=work,check=True)")
    path.rename(out/meta["code_file"])
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
