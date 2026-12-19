"""Verify code identity and record private Kaggle metadata without downloading weights."""
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase09-extend-v1"


def source(folder):
    meta = json.loads((folder/"kernel-metadata.json").read_text())
    nb = json.loads((folder/meta["code_file"]).read_text())
    return meta, [(c["cell_type"],"".join(c["source"]).replace("\r\n","\n").rstrip())
                  for c in nb["cells"]]


def receipt(folder, saved, version, gpu):
    orig, cells = source(folder)
    meta, copy = source(saved)
    assert cells == copy
    assert sorted(orig["kernel_sources"]) == sorted(meta["kernel_sources"])
    assert orig["id"] == meta["id"] and "id_no" not in orig
    assert all(m["is_private"] and m["enable_gpu"] == gpu and
               not (m["enable_tpu"] or m["enable_internet"]) for m in [meta,orig])
    if gpu:
        assert meta["machine_shape"] == "NvidiaTeslaT4"
        assert cells[-2][1].startswith("# 학습 진행률") and "show_training(" in cells[-1][1]
    return dict(version=f"{meta['id']}/{version}",url=f"https://www.kaggle.com/code/{meta['id']}/versions/{version}",
                cells=len(cells),source_sha256=sha256(json.dumps(cells).encode()).hexdigest(),
                is_private=True,inputs=sorted(meta["kernel_sources"]),internet=False,
                machine=meta["machine_shape"],image=meta.get("docker_image"))


if __name__ == "__main__":
    from phase09_extend_notebook import plan
    base = Path(sys.argv[1])
    r = receipt(base/"new",base/"saved",1,True)
    r.update(plan=plan(),submission="--no-run",expected_card="/kaggle/working/extend/extend_gpu.json")
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"gpu_notebook.json").write_text(json.dumps(r,indent=2)+"\n")
