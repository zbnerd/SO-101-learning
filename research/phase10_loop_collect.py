"""Version, input, observation and full denominator checks for Phase 10.2 only."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
import sys
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
from phase09_adapt_archive import source
from phase09_range_archive import verify
import phase09_pitch_collect as prior
from phase10_loop_cpu import DEV, FINAL, OUT, FIG, read, save, load, digest


def observations(trials, readings, adopted):
    seen = defaultdict(list)
    used = defaultdict(list)
    for r in readings:
        seen[r["track"]].append(r)
    for r in adopted:
        used[r["track"]].append(r)
    assert set(used) <= set(seen) == {r["track"] for r in trials}
    for x in trials:
        key = x["track"]
        rows = seen[key]
        ids = [int(r["packet"]) for r in rows]
        assert ids == sorted(set(ids)) and ids[0] == 0
        dl = x["policy"] in ("C","D")
        assert all(r["source"] == ("whole_depth" if dl else "depth") for r in rows+used[key])
        for r in rows:
            assert 0 <= int(r["step"]) <= int(x["steps"])
            assert float(r["capture_ms"]) <= float(r["returned_ms"])
            if dl:
                assert float(r["capture_ms"]) <= float(r["done_ms"]) <= float(r["returned_ms"])
                assert len(r["rgb_sha"]) == 64 and 0 <= float(r["iou"]) <= 1
                assert (int(r["detections"]) > 0) == (float(r["conf"]) >= .25)
                if r["reason"] == "clear":
                    assert r["proposal"] == "clear" and int(r["detections"]) == 1
            else:
                assert not r.get("net_ms")
        assert int(bool(used[key])) == int(x["first_bin"])
        assert not int(x["transfer"] or 0) or any(r["state"]=="VERIFY_DESTINATION" for r in used[key])
        for u in used[key]:
            # VERIFY_FREE_SPACE uses the frozen local depth scan with the approved bin as prior.
            # "source" here is its upstream pipeline, not a new detector invocation.
            if u["state"] == "VERIFY_FREE_SPACE":
                assert int(x["transfer"])
                continue
            related = [r for r in rows if int(r["packet"]) <= int(u["through"]) and r["sim_s"] == u["sim_s"]]
            assert related and any(r["reason"] == "clear" for r in related)
            assert float(u["reflected_ms"]) >= float(related[-1]["returned_ms"])


def collect(folder, job, version=1):
    raw = folder/(job+"out")
    meta, cells = source(folder/job)
    live, saved = source(folder/(job+"src"))
    assert cells == saved and meta["id"] == live["id"] == "geekdele/so101-rpl-"+job
    for x in (meta,live):
        assert x["is_private"] and not any(x[k] for k in ("enable_internet","enable_gpu","enable_tpu"))
    assert sorted(x.split("/")[1] for x in meta["kernel_sources"]) == sorted(x.split("/")[1] for x in live["kernel_sources"])
    files = set((raw/"files.txt").read_text().splitlines())
    root = OUT/job
    path = DEV if job in ("loop-dev","loop-proof") else FINAL
    run = load(raw/"runtime.json")
    assert run["job"] == job and run["allocation"] == digest(path)
    if job in load(path)["jobs"]:
        assert run["weight"] == load(path)["weight"] and run["confidence"] == .25
        rows, receipts = read(raw/"trials.csv"), read(raw/"receipts.csv")
        with patch.object(prior, "allocation", return_value=path):
            prior.check(rows, receipts, files, job)
        observations(rows, read(raw/"observations.csv"), read(raw/"adoptions.csv"))
        dest = FIG/job/"replay.zip"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(raw/"replay.zip") as archive:
            assert archive.testzip() is None and len(rows)==len(archive.namelist())
            for row in rows:
                with np.load(BytesIO(archive.read(row["track"]+".npz")), allow_pickle=False) as data:
                    verify(row, data)
        copyfile(raw/"replay.zip",dest)
    checks = {}
    root.mkdir(parents=True, exist_ok=True)
    for p in sorted(raw.iterdir()):
        if p.name not in files or p.name.startswith("progress") or p.suffix not in (".csv",".json",".zip"):
            continue
        checks[p.name] = digest(p)
        if p.suffix != ".zip":
            copyfile(p,root/p.name)
    save(root/"run.json",dict(id=meta["id"],version=version,inputs=meta["kernel_sources"],models=meta["model_sources"],
         private=True,gpu=False,source=sha256(json.dumps(cells).encode()).hexdigest(),
         image=live.get("docker_image"),remote=sorted(files),sha256=checks))
    print(job, len(files), "remote files", len(checks), "verified downloads")


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv)>3 else 1)
