"""Prepare a private CPU notebook from the archived goal-viewer v1, without running it."""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ("phase09_randomized.py","phase09_range_layout.py","phase09_range.py")


def prepare(source,out,batch):
    meta = json.loads((source/"kernel-metadata.json").read_text())
    assert meta["id"]=="geekdele/so101-phase09-goal-viewer"
    nb = json.loads((source/meta["code_file"]).read_text())
    slug = "so101-phase09-"+batch
    for k in ("id_no","docker_image","machine_shape","kernel_version_number"):
        meta.pop(k,None)
    meta.update(id="geekdele/"+slug,code_file=slug+".ipynb",title="SO101 Phase09 "+batch.title(),
                is_private=True,enable_internet=False,enable_gpu=False,enable_tpu=False)
    meta["kernel_sources"] = [s for s in meta["kernel_sources"] if not s.endswith("goal-residual")]
    cells = nb["cells"]
    if batch=="range-context":
        meta["kernel_sources"] = ["geekdele/so101-phase09-"+k for k in
                                  ("goal-bc","paired1","paired2")]
        # Only the archived records and training summary are needed.
        cells[:] = [cells[0],cells[-1]]
    cells[0]["source"] = "# 9o·9p 위치 일반화와 제어 분담 / "+batch+"\nCPU 전용. 동결 정책과 사후 채점 분리."
    for c in cells[1:]:
        c["source"] = "".join(c["source"])
        c["outputs"],c["execution_count"] = [],None
    for c in cells[2:-1]:
        header,body = c["source"].split("\n",1)
        assert header.startswith("%%writefile ")
        file = ROOT/"research"/Path(header).name
        # Earlier notebooks include a few duplicate writes. Use the final frozen version.
        c["source"] = header+"\n"+file.read_text()
    template = cells[-2]
    inputs = [*(ROOT/"research"/n for n in EXTRA), ROOT/"results/phase09-pick-v3/pick.json"]
    for file in inputs if batch!="range-context" else []:
        cell = copy.deepcopy(template)
        cell["source"] = "%%writefile /kaggle/temp/so101_full/"+file.name+"\n"+file.read_text()
        cells.insert(-1,cell)
    cells[-1]["source"] = f"subprocess.run([sys.executable,'-u','phase09_range.py','{batch}'],cwd=work,check=True)"
    if batch=="range-context":
        cells[-1]["source"] = (ROOT/"research/phase09_range_context.py").read_text()
    out.mkdir(exist_ok=True,parents=True)
    (out/meta["code_file"]).write_text(json.dumps(nb,ensure_ascii=False))
    (out/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("batch",choices=("positions","paired1","paired2","range-context"))
    args = cli.parse_args()
    prepare(args.source,args.out,args.batch)
