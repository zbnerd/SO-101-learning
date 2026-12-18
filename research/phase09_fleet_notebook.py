"""Build private CPU 9o from archived goal-viewer v1. No submission here."""

import json
from copy import deepcopy
from pathlib import Path
import sys

from phase09_payload_notebook import create, ROOT


def build(base, out, phase, eligible):
    create(base, out, "fleet", "fleet")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not (meta["enable_gpu"] or meta["enable_internet"])
    path = out / meta["code_file"]
    nb = json.loads(path.read_text())
    cells = nb["cells"]
    cells[0]["source"] = "# Phase 9o · 다중 물체 인식과 형상별 파지\nCPU 전용. " + phase
    for f in sorted((ROOT / "research").glob("phase09_fleet*.py")):
        if f.stem.endswith(("_notebook", "_report", "_viewer")):
            continue
        if f.stem.endswith("_clearance") and phase != "clearance":
            continue
        cell = deepcopy(cells[-2])
        cell["source"] = (
            "%%writefile /kaggle/temp/so101_full/" + f.name + "\n" + f.read_text()
        )
        cells.insert(-1, cell)
    args = (
        ["phase09_fleet_clearance.py"]
        if phase == "clearance"
        else ["phase09_fleet.py", phase, *eligible]
    )
    cells[-1]["source"] = (
        f"subprocess.run([sys.executable, '-u', *{args!r}], cwd=work, check=True)"
    )
    path.write_text(json.dumps(nb, ensure_ascii=False))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
