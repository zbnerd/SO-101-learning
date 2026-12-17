"""Phase 9c · match the viewer to a small diagnostic figure from the original cameras."""
from pathlib import Path
from time import perf_counter
import json, hashlib, subprocess
import numpy as np
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

start = perf_counter()
root = Path("/kaggle/input/datasets/geekdele/so101-bench-real-sample/so101_bench_sample")
out = Path("/kaggle/working")
audit, = Path("/kaggle/input").rglob("video_alignment.json")
assert sha(audit)=="62563597f97683300ce2bbcc0d0c6c0eab09d1b675230aea9caa446d439eb93d"
align = json.loads(audit.read_text())
assert len(align["task_texts"])==1
pairs = audit.with_name("video_pairs.parquet")
assert sha(pairs)==align["pairs_sha256"]
df = pq.read_table(pairs,filters=[("split","=","validation")]).to_pandas()
df = df.sort_values(["episode_index","frame_index"]).reset_index(drop=True)
rows = df[df.episode_index==df.episode_index.min()]
path, = Path("/kaggle/input").rglob("full_video.json")
assert sha(path)=="b966a2d04c2b51f7f6090f9ed7ec08d6803d8bc1050597099b4f7db92ac3393f"
data = path.with_name("rows.npz")
assert sha(data)==json.loads(path.read_text())["files"]["rows.npz"]
with np.load(data,allow_pickle=False) as z:
    mask = (~z["train"]) & (z["ep"]==rows.episode_index.iloc[0])
    assert mask.sum()==len(rows)==395 and np.array_equal(z["frame"][mask],rows.frame_index)
    assert np.array_equal(z["task"][mask],rows.task_index)
times = [0,120,156,190,232,265,300,394]
selected = rows.iloc[times]
fig,axes = plt.subplots(4,4,figsize=(15,12),layout="constrained")
for j,view in enumerate(("overhead","wrist")):
    assert selected[view+"_file"].nunique()==1
    rel = selected[view+"_file"].iloc[0]
    ids = selected[view+"_index"].tolist()
    assert np.all(np.diff(ids)>0) and ids[-1]<align["streams"][rel]["frames"]
    filt = "+".join(f"eq(n,{n})" for n in ids)
    raw = subprocess.check_output(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(root/rel),
        "-map","0:v:0","-vf","select='"+filt+"'","-vsync","0","-frames:v",str(len(ids)),
        "-pix_fmt","rgb24","-f","rawvideo","-"])
    images = np.frombuffer(raw,np.uint8).reshape(len(ids),480,640,3)
    for i,(t,im) in enumerate(zip(times,images,strict=True)):
        ax = axes[2*(i//4)+j,i%4]
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(f"{view}    {t/30:.2f} s")
fig.suptitle(align["task_texts"][0],fontsize=17)
fig.savefig(out/"real_views.jpg",dpi=125)
summary = dict(alignment_sha256=sha(audit),video_sha256=sha(path),task=align["task_texts"][0],
               source_sha256=sha(Path(__file__)),frames=len(rows),times_s=[i/30 for i in times],
               figure_sha256=sha(out/"real_views.jpg"),seconds=perf_counter()-start)
(out/"scenario.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)
