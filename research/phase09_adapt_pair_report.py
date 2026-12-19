"""Validate and summarize the private 9r-e two-worker check, without loading weights."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt

from phase09_adapt_archive import OUT, FIG, source
from phase09_adapt_design import BATCH, UPDATES, gpu_check_pair
from phase09_domain_report import write

KERNEL = "geekdele/so101-phase09-adapt-check"


def verify_pair(doc):
    assert doc["study"] == "diffusion_pair" and doc["batch"] == BATCH and doc["updates"] == UPDATES
    assert list(doc["splits"]) == ["17"]
    split = doc["splits"]["17"]
    assert len(split["train"]) == len(set(split["train"])) == 17
    assert len(split["validation"]) == len(set(split["validation"])) == 13
    assert set(split["train"]).isdisjoint(split["validation"])
    raw = {k: split[k] for k in ("train", "validation", "source")}
    assert hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest() == split["split_sha256"]
    runs = doc["runs"]
    assert [(r["size"], r["kind"], r["seed"], r["mode"]) for r in runs] == gpu_check_pair()
    for r in runs:
        assert r["split"] == split["split_sha256"] and r["seen"] == split["train_frames"]
        assert len(r["sha256"]) == 64 and r["name"] == f"diffusion_{r['mode']}_17_47"
        assert sorted(w["rank"] for w in r["workers"]) == [0, 1]
        assert all(w["same"] and w["rows"] == UPDATES*BATCH//2 and
                   "T4" in w["device"] and w["peak_mib"] > 0 for w in r["workers"])
        assert [c["step"] for c in r["curve"]] == list(range(100, UPDATES+1, 100))


def report(base):
    meta, cells = source(base/"checksrc")
    assert meta["id"] == KERNEL and meta["is_private"] and not meta["enable_internet"]
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["enable_gpu"]
    assert cells[-2].startswith("# 학습 진행률") and "--check-pair" in cells[-1]
    saved = base/"saved"
    doc = json.loads((saved/"adapt_pair.json").read_text())
    assert doc == json.loads((saved/"progress.json").read_text())
    verify_pair(doc)
    manifest = (base/"kfiles").read_text()
    for r in doc["runs"]:
        assert r["name"]+".pt" in manifest
        assert r["curve"] == json.loads((saved/(r["name"]+"_curve.json")).read_text())
    # Keep full split IDs and checkpoints on Kaggle.
    doc.pop("splits")
    doc.update(version=KERNEL+"/1", output="/kaggle/working/adapt_pair.json",
               source_sha256=hashlib.sha256(json.dumps(cells).encode()).hexdigest(),
               image=meta.get("docker_image"))
    (OUT/"gpu_pair.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n")
    write(OUT, "gpu_pair_curve.csv", [dict(name=r["name"], **c) for r in doc["runs"] for c in r["curve"]])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, k, title in zip(axes, ("train_deg", "val_deg"), ("Train sample", "Validation sample")):
        for r, color, label in zip(doc["runs"], ("#545991", "#007760"),
                                   ("Random initialization", "Real data pretraining")):
            ax.plot([c["step"] for c in r["curve"]], [c[k] for c in r["curve"]],
                    label=label, color=color, marker="o", ms=4)
        ax.set(xlabel="Optimizer updates", ylabel="Joint command RMSE (degrees)", title=title)
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("Diffusion   /   17 simulation demonstrations   /   seed 47   /   T4 × 2", fontweight="bold")
    fig.savefig(FIG/"gpu_pair.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
