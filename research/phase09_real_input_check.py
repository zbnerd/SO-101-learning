"""Private Kaggle CPU. Validate 9r-g input alignment without training or acquiring videos."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from phase09_real_stream import COUNT, N, Streams, read_rows, apply_issues, tensors, statistics


def main():
    rows = read_rows()
    i = int(np.searchsorted(rows["starts"], 215562))
    assert rows["starts"][i] == 215562 and rows["sizes"][i] == 680
    assert not rows["views"][i, 0]
    assert sum(rows["sizes"]) == N and len(rows["ep"]) == COUNT
    result = dict(episodes=COUNT, frames=N, cases=rows["issues"],
                  reasons=dict(Counter(e["reason"] for e in rows["issues"])))
    print("Metadata", result["reasons"], flush=True)
    print("Reported episode", rows["ep"][i], rows["views"][i], flush=True)
    out = Path("/kaggle/working/input_check.json")
    out.write_text(json.dumps(result, indent=2))
    assert all(np.isfinite(x).all() for x in statistics(rows).values())
    tmp = Path("/kaggle/temp/input_check")
    tmp.mkdir(exist_ok=True, parents=True)
    streams = Streams(rows, tmp)
    # Read cached videos only. Inspect the first training block and the exact failing block.
    result["blocks"] = []
    for number, (start, end) in enumerate(rows["spans"]):
        if number != 0 and not start <= i < end:
            continue
        errors = streams.block(number)
        apply_issues(rows, errors)
        rgb = np.load(tmp/f"batch{number%2}.npy", mmap_mode="r")
        x, y, valid, tasks, mask = tensors(rows, start, end)
        assert len(x) == len(rgb) and mask.shape == rgb.shape[:2]
        assert not np.any(rgb[~mask])
        count = dict(number=number, total=len(x), paired=int(mask.all(1).sum()),
                     joint_only=int((~mask.any(1)).sum()), issues=errors)
        result["blocks"].append(count)
        print("Decoded", count, flush=True)
        out.write_text(json.dumps(result, indent=2))
    assert len(result["blocks"]) == 2
    print("Input OK", flush=True)


if __name__ == "__main__":
    main()
