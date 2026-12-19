"""Run after validation of saved Kaggle versions. No uploads and no notebook execution."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from phase10_archive import OUT, save

EXECUTIONS = {
    "09-fleet":4,
    "09-adapt-pilot":5,
    "10-observation":4,
    "10-reference":2,
    "10-residual":3,
}


def elapsed(folder):
    rows = []
    for name,count in EXECUTIONS.items():
        slug = "so101-phase"+name
        for version in range(1,count+1):
            path = folder/name/str(version)/(slug+".log")
            raw = path.read_bytes()
            events = json.loads(raw)
            t = max(float(x["time"]) for x in events)
            if t<=0 or not any("__results__.html" in r["data"] for r in events):
                raise ValueError(f"missing output conversion in {path}")
            rows.append(dict(kernel="geekdele/"+slug,version=version,cpu=True,
                             last_log_s=round(t,3),log_sha256=sha256(raw).hexdigest()))
    save(OUT/"kaggle_costs.csv",rows)
    return rows


if __name__=="__main__":
    print("Sum of elapsed log times in minutes, parallel runs counted separately",
          round(sum(x["last_log_s"] for x in elapsed(Path(sys.argv[1])))/60,2))
