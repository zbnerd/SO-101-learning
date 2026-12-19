"""Private CPU read-only verification of v1 episode files. No physics replay or re-collection."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run():
    # A single specific prior kernel is the only input. The builder pins CSV digests.
    src, = Path("/kaggle/input").rglob("attempts.csv")
    ledger = json.loads(Path("extend_data_v1.json").read_text())
    for name,expected in ledger["outputs"].items():
        assert digest(src.with_name(name)) == expected
    with src.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48 and {int(r["seed"]) for r in rows} == set(range(3600000,3600048))
    assert len({r["scene"] for r in rows}) == 48
    assert {p.name for p in src.parent.glob("episode_*.npz")} == {r["file"] for r in rows if r["file"]}
    checks = []
    for row in rows:
        raw = src.with_name(row["track"]+".npz")
        assert digest(raw) == row["audit_sha256"]
        rec = dict(seed=row["seed"],raw=raw.name,raw_sha256=row["audit_sha256"])
        if row["file"]:
            assert row["category"] in ("normal","recovery") and int(row["strict_complete"])
            assert int(row["accepted"]) == int(row["category"]=="normal")
            demo = src.with_name(row["file"])
            assert digest(demo)==row["sha256"] and demo.stat().st_size==int(row["bytes"])
            n = int(row["frames"])
            with np.load(demo,allow_pickle=False) as f, np.load(raw,allow_pickle=False) as audit:
                assert set(f.files)=={"timestamp","q","v","rgb","subcommands","action"}
                assert f["q"].shape == f["v"].shape == f["action"].shape == (n,6)
                assert f["subcommands"].shape == (n,20,6)
                assert np.array_equal(f["q"],audit["q"][:-1])
                assert np.array_equal(f["v"],audit["velocity"][:-1])
                assert np.array_equal(f["subcommands"].reshape(-1,6),audit["commands"])
                assert np.array_equal(f["action"],f["subcommands"][:,-1])
                assert np.allclose(f["timestamp"],audit["time"][:-1],rtol=0,atol=1e-8)
                assert np.allclose(f["timestamp"],np.arange(n)*.0333334,rtol=0,atol=1e-8)
                images = f["rgb"]
                assert images.dtype == np.uint8 and images.shape == (n,2,96,128,3)
                assert images.std(axis=(2,3,4)).min()>1
            rec.update(demo=row["file"],demo_sha256=row["sha256"],frames=n)
        checks.append(rec)
    assert sum("demo" in r for r in checks) == 14
    Path("/kaggle/working/extend_recheck.json").write_text(json.dumps(
        dict(source=ledger["version"],verified=checks,numpy=np.__version__),indent=2))


if __name__ == "__main__":
    run()
