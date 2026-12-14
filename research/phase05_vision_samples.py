"""Kaggle CPU. Export native-resolution, unlabeled Train views and continuous tracking clips."""

import json
from pathlib import Path
import subprocess
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED

import cv2
import numpy as np
import pyarrow.parquet as pq

from phase02_clustering import SPLIT_HASH, digest, read_input

OUT = Path("/kaggle/working/vision_samples")
VIEWS = ("overhead", "wrist")
PAIR_HASH = "156ddbb5cd7774b92395d4f51ad5aa7dded9cec069a61cdf51af64cf352d9afe"


def extract(root, rel, rows, view, stream, archive):
    """Use FFmpeg display order, identical to the Phase 5a decoded-frame index."""
    if digest(root/rel) != stream["sha256"]:
        raise ValueError("Changed source video")
    rows = rows.sort_values(view+"_index")
    ids = rows[view+"_index"].to_numpy(dtype=int)
    assert ids[0]>=0 and ids[-1]<stream["frames"] and np.all(np.diff(ids)>0)
    runs = np.split(ids, np.flatnonzero(np.diff(ids)>1)+1)
    filt = "+".join(f"between(n,{a[0]},{a[-1]})" for a in runs)
    cmd = ["ffmpeg","-nostdin","-loglevel","error","-xerror","-i",str(root/rel),
           "-map","0:v:0","-vf",f"select='{filt}'","-vsync","0","-pix_fmt","bgr24","-f","rawvideo","-"]
    print(view, rel, len(ids), flush=True)
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as ff:
        for filename in rows[view+"_path"]:
            raw = ff.stdout.read(480*640*3)
            if len(raw) != 480*640*3:
                raise ValueError(f"Missing display frame in {rel}")
            bgr = np.frombuffer(raw,dtype=np.uint8).reshape(480,640,3)
            ok, png = cv2.imencode(".png",bgr,[cv2.IMWRITE_PNG_COMPRESSION,1])
            if not ok:
                raise ValueError("PNG encoding failed")
            archive.writestr(filename,png.tobytes())
        if ff.stdout.read(1) or ff.wait()!=0:
            raise ValueError(f"Unexpected frame count or FFmpeg error in {rel}")


def main():
    t0 = perf_counter()
    root, split, pca, _ = read_input()
    pca.close()
    audit_path, = Path("/kaggle/input").rglob("video_alignment.json")
    audit = json.loads(audit_path.read_text())
    pairs = audit_path.with_name("video_pairs.parquet")
    assert audit["split_sha256"]==SPLIT_HASH and digest(pairs)==audit["pairs_sha256"]==PAIR_HASH
    df = pq.read_table(pairs,filters=[("split","=","train")]).to_pandas()
    df = df.sort_values(["episode_index","frame_index"]).reset_index(drop=True)
    assert len(df)==23289 and set(df.episode_index).issubset(split["episode_ids"]["train"])
    assert df.episode_index.nunique()==34
    chosen, anchors, clip = [],set(),set()
    for _,part in df.groupby("episode_index",sort=True):
        assert len(part)>=32 and np.all(np.diff(part.frame_index)==1)
        keep = part.index[np.linspace(0,len(part)-1,5,dtype=int)]
        center = int(keep[2])
        seq = np.arange(center-7,center+8)
        assert all(i in part.index for i in seq) and set(keep).intersection(seq)=={center}
        for view in VIEWS:
            assert part[view+"_file"].nunique()==1 and np.all(np.diff(part[view+"_index"])==1)
        chosen.extend(sorted(set(keep).union(seq)))
        anchors.update(keep)
        clip.update(seq)
    sample = df.loc[chosen].copy()
    sample["anchor"] = sample.index.isin(anchors)
    sample["clip"] = sample.index.isin(clip)
    for view in VIEWS:
        sample[view+"_path"] = [f"{view}/ep{e:05d}_f{f:06d}.png"
                                for e,f in zip(sample.episode_index,sample.frame_index,strict=True)]
    OUT.mkdir(parents=True,exist_ok=True)
    bundle = OUT/"train_views.zip"
    with ZipFile(bundle,"w",compression=ZIP_STORED) as archive:
        for view in VIEWS:
            for rel,part in sample.groupby(view+"_file"):
                extract(root,rel,part,view,audit["streams"][rel],archive)
    records = sample[["episode_index","frame_index","timestamp","anchor","clip",
                      "overhead_path","wrist_path"]].to_dict("records")
    manifest = OUT/"train_samples.json"
    manifest.write_text(json.dumps(records,allow_nan=False))
    with ZipFile(bundle) as z:
        assert len(set(z.namelist()))==len(records)*2==1292
        for v in VIEWS:
            for row in records:
                bgr = cv2.imdecode(np.frombuffer(z.read(row[v+"_path"]),dtype=np.uint8),cv2.IMREAD_COLOR)
                assert bgr.shape==(480,640,3)
    template = [{"image":row[v+"_path"],"camera":v,"review_status":"unreviewed",
                 "instances":None} for row in records if row["anchor"] for v in VIEWS]
    assert len(template)==340
    (OUT/"review_template.json").write_text(json.dumps(template,indent=2))
    report={"source_sha256":digest(Path(__file__)),"split_sha256":SPLIT_HASH,"pairs_sha256":PAIR_HASH,
            "bundle_sha256":digest(bundle),"manifest_sha256":digest(manifest),"png_count":2*len(records),
            "train_episodes":34,"review_images":len(template),"clip_frames_per_camera":len(clip),
            "review_clip_overlap_per_camera":len(clip.intersection(anchors)),"shape_bgr":[480,640,3],
            "archive_bytes":bundle.stat().st_size,"opencv":cv2.__version__,"numpy":np.__version__,
            "ffmpeg":subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0],
            "seconds":perf_counter()-t0}
    (OUT/"sample_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
