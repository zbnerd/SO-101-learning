"""Assemble one private CPU notebook for each fixed Train shard."""
import json
import sys
from pathlib import Path

from phase09_payload_notebook import ROOT, create
from phase09_extend_spec import cases


def prepare(base, out, shard):
    list(cases(shard))  # Reject reserved scenes before constructing an upload.
    create(base, out, f"extend-data-{shard:02d}", "data")
    card = out/"kernel-metadata.json"
    meta = json.loads(card.read_text())
    assert meta["is_private"] and not (meta["enable_gpu"] or meta["enable_internet"])
    meta["kernel_sources"] = [s for s in meta["kernel_sources"] if not s.endswith("goal-bc")]
    meta["kernel_sources"] += ["geekdele/so101-phase09-expert-train-"+k for k in ("a","b")]
    path = out/meta["code_file"]
    book = json.loads(path.read_text())
    cells = book["cells"]
    cells[0]["source"] = (f"# 9r-f · 단일 큐브 전문가 시연 수집 {shard:02d}\n"
                          "학습 후보 전용 48회. 9q-g E와 기존 안전 기준을 유지하고 복구 시연은 구분한다.")
    for name in ("phase09_experts.py","phase09_extend_spec.py","phase09_extend_data.py"):
        cells.insert(-1, dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                              source=f"%%writefile /kaggle/temp/so101_full/{name}\n"+
                                     (ROOT/"research"/name).read_text()))
    cells[-1]["source"] = ("subprocess.run([sys.executable,'-u','phase09_extend_data.py',"
                           f"'{shard}'],cwd=work,check=True)")
    path.write_text(json.dumps(book,ensure_ascii=False))
    card.write_text(json.dumps(meta,indent=2))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
