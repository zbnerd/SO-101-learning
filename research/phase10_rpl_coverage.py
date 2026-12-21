"""Metadata census only. Never load a camera pixel or export episode IDs."""
from pathlib import Path
import csv
import json
import numpy as np
from phase10_rpl_real import pinned,O


def main():
    cfg=json.loads(Path("rpl.json").read_text())
    cache={k:pinned(k,v) for k,v in cfg["cache"].items()}
    groups=json.loads(pinned("episode_split.json",cfg["split"]).read_text())["episode_ids"]
    assert sorted(i for s in groups.values() for i in s)==list(range(4367))
    with np.load(cache.pop("timeline.npz"),allow_pickle=False) as t:
        views,starts,tid,sizes=t["views"],t["starts"],t["tid"],t["sizes"]
        assert np.array_equal(t["ep"],np.arange(4367)) and np.array_equal(np.diff(starts),sizes)
        vocab=json.loads(t["meta"].tobytes())["vocab"]
    records=[]
    for p in cache.values():
        info=json.loads(p.read_text())
        assert info["complete"]
        records.extend(info["blocks"])
    offset=0
    for k,b in enumerate(sorted(records,key=lambda r:r["index"])):
        a,z=b["episodes"]
        assert a==offset and b["index"]==k and starts[z]-starts[a]==b["frames"]
        for issue in b["issues"]:
            ep=issue["index"]
            assert a<=ep<z and issue["episode"]==ep
            views[ep,("overhead","wrist").index(issue["view"])]=False
        offset=z
    assert len(records)==289 and offset==4367
    rows=[]
    overhead,wrist=np.repeat(views,sizes,axis=0).T
    for split,episodes in groups.items():
        mask=np.repeat(np.isin(np.arange(4367),episodes),sizes)
        row=dict(split=split,episodes=len(episodes),frames=int(mask.sum()),
                 overhead=int((mask&overhead).sum()),wrist=int((mask&wrist).sum()),
                 paired=int((mask&overhead&wrist).sum()),neither=int((mask&~overhead&~wrist).sum()))
        if split=="train":
            mention=np.isin(tid,[int(k) for k,v in vocab.items() if "plastic bin" in v.lower()])
            candidates=mask&overhead&mention
            row.update(mentioned_frames=int(candidates.sum()),
                       mentioned_episodes=int(np.add.reduceat(candidates.astype(int),starts[:-1]).astype(bool).sum()),
                       overhead_episodes=int(views[episodes,0].sum()))
        rows.append(row)
    assert sum(r["frames"] for r in rows)==2465943
    with (O/"coverage.csv").open("w") as stream:
        writer=csv.DictWriter(stream,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (O/"coverage.json").write_text(json.dumps(dict(rows=rows,blocks=289,split=cfg["split"],
                pixels_read=0,optimizer_steps=0,source=cfg["cache"]),indent=2))
    print(rows,flush=True)


if __name__=="__main__":
    main()
