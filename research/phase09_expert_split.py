"""One immutable split record, including scene hashes for the data pilot."""
import subprocess
from phase09_gates_protocol import fresh, digest, R,OUT,save
from phase09_expert import unique_split


def generate():
    jobs=fresh(3951000,3)[:10]
    for i,item in enumerate(jobs):
        item.update(split="train" if i<6 else "validation" if i<8 else "test")
    unique_split([dict(id=str(i),**x) for i,x in enumerate(jobs)])
    path=OUT/"records.json"
    if path.exists():
        raise FileExistsError(path)
    save(path,dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   source={p.name:digest(p) for pattern in ("phase09_expert*.py","phase09_gates_ledger.py",
                       "phase09_range.py","phase09_fsm_task.py","phase09_fsm_core.py") for p in R.glob(pattern)},
                   environment=dict(hz=600,control=30,seconds=30,pad_n=12,load_n=3),pilot=jobs))


if __name__=="__main__":
    generate()
