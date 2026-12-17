"""Phase 9c. Paired frequency analysis of previously recorded 30 Hz joint poses."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results"
OUT = RESULTS/"phase09-spectrum-v1"
FIG = ROOT/"figures/phase09/spectrum.png"
FPS = 30
AXES = ("shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll")
SEEDS = (11,23,37,53,71)
DESIGN = {"A":(0,1), "C":(0,4), "G":(3,1), "F":(3,4)}
BAND = (5.75,6.25)
COLORS = {"A":"#546477","C":"#4989be","G":"#cb732b","F":"#b53750","E":"#168578"}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def power(x, hann=False):
    """Summed one-sided bin powers divided by axis count, without DC or padding."""
    n=len(x)
    w=np.hanning(n) if hann else np.ones(n)
    centered=x-x.mean(0)
    z=np.fft.rfft(centered*w[:,None],axis=0)
    p=(abs(z)**2).mean(1)/(n*(w@w))
    p[1:1+(n-1)//2]*=2
    p[0]=0
    if not hann:
        np.testing.assert_allclose(p.sum(),np.mean(centered**2),rtol=1e-10,atol=1e-14)
    return np.fft.rfftfreq(n,1/FPS),p


def similarity(v,lag):
    x,y=v[:-lag],v[lag:]
    scale=np.sum(x*x+y*y)
    return float(2*np.sum(x*y)/scale) if scale else None


def measure(q,hits=None):
    assert q.shape[1]==5 and np.isfinite(q).all()
    v=np.diff(q,axis=0)*FPS
    a=np.diff(v,axis=0)*FPS
    hz,p=power(v)
    _,taper=power(v,True)
    hf=hz>=5
    band=(hz>=BAND[0]) & (hz<=BAND[1])
    assert p.sum()>0 and taper.sum()>0
    out=dict(steps=len(v),move_deg=float(np.rad2deg(np.mean(v*v)**.5)/FPS),
             accel_rms=float(np.mean(a*a)**.5),peak_hz=float(hz[p.argmax()]),
             high_rms=float(p[hf].sum()**.5),
             high_pct=float(100*p[hf].sum()/p.sum()),band_pct=float(100*p[band].sum()/p.sum()),
             band_rms=float(p[band].sum()**.5),hann_high_pct=float(100*taper[hf].sum()/taper.sum()),
             hann_peak_hz=float(hz[taper.argmax()]),lag1=similarity(v,1),lag5=similarity(v,5))
    if hits is not None:
        assert hits.shape==(len(q),)
        # A second difference centered at t uses q(t-1), q(t), q(t+1).
        keep=~(hits[:-2]|hits[1:-1]|hits[2:])
        out.update(kept=int(keep.sum()),clean_accel=float(np.mean(a[keep]**2)**.5))
    return out,p


def pooled(rows):
    """Weight by samples for RMS, and by seed/episode for spectral percentages."""
    def rms(key,weights):
        return float(np.average([r[key]**2 for r in rows],weights=weights)**.5)
    n=np.array([r["steps"] for r in rows])
    out={k:float(np.mean([r[k] for r in rows])) for k in
         ("high_pct","band_pct","hann_high_pct","lag1","lag5")}
    out.update(count=len(rows),move_deg=rms("move_deg",n),accel_rms=rms("accel_rms",n-1),
               band_rms=rms("band_rms",n),high_rms=rms("high_rms",n),
               peak_hz=[r["peak_hz"] for r in rows])
    if "kept" in rows[0]:
        keep=[r["kept"] for r in rows]
        out.update(kept=sum(keep),clean_accel=rms("clean_accel",keep))
    return out


def contrast(group):
    # Each comparison reuses the same five scene seeds; never treat frames as trials.
    out={}
    for name,weights in {"G-A":{"G":1,"A":-1},"F-C":{"F":1,"C":-1},
                         "C-A":{"C":1,"A":-1},"F-G":{"F":1,"G":-1},
                         "(F-C)-(G-A)":{"F":1,"C":-1,"G":-1,"A":1}}.items():
        out[name]={}
        for key in ("high_pct","band_pct","high_rms","band_rms","accel_rms"):
            delta=[sum(w*group[k][s][key] for k,w in weights.items()) for s in SEEDS]
            out[name][key]=dict(mean=float(np.mean(delta)),by_seed=delta)
    return out


def archived(manifest,case,match,masked):
    index=json.loads(manifest.read_text())
    assert index["frequency_hz"]==FPS and index["status"]=="verified"
    source={manifest.name:digest(manifest)}
    groups=defaultdict(lambda: defaultdict(dict))
    params={}
    spectra=defaultdict(list)
    windows=[]
    first={}
    for entry in index["files"]:
        if entry["model"]!="bc" or entry["seconds"]!=48:
            continue
        k=entry["condition"]
        label="A" if k=="original" else k
        seed=entry["seed"]
        assert label in "ABCDEFGJ" and seed in SEEDS and seed not in groups["closed"][label]
        path=manifest.parent/entry["file"]
        assert digest(path)==entry["sha256"]
        data=np.genfromtxt(path,names=True,delimiter=",",dtype=None,encoding="utf-8")
        assert len(data)==1441 and (data["speed"]==4).all() and (data["seed"]==seed).all()
        assert np.array_equal(data["frame"],np.arange(1441))
        np.testing.assert_allclose(data["sim_time_s"],np.arange(1441)/FPS,rtol=0,atol=1e-9)
        q=np.column_stack([data[f"q_rad_{j}"] for j in AXES])
        u=np.column_stack([data[f"applied_rad_{j}"][:-1] for j in AXES])
        before=np.column_stack([data[f"before_rad_{j}"][:-1] for j in AXES])
        if label=="A":
            control=case/f"A_seed_{seed}.csv.gz"
            a=json.loads((RESULTS/"phase09-ablation-ab-v1/A.json").read_text())
            assert digest(control)==next(r["sha256"] for r in a["episodes"] if r["seed"]==seed)
            events=np.genfromtxt(control,names=True,delimiter=",")
            np.testing.assert_allclose(events["next_s"],data["sim_time_s"][1:],rtol=0,atol=1e-8)
            np.testing.assert_allclose(np.column_stack([events[f"q_next_{i}"] for i in range(5)]),
                                       q[1:],rtol=0,atol=1e-7)
            hits=np.r_[False,(events["hit_0"]+events["hit_1"])>0]
        else:
            hits=(data["touch_table"]+data["touch_bin"])>0
        row,spec=measure(q,hits)
        if label in DESIGN:
            # Verify the delay at the point of application, including the home hold.
            meta,=RESULTS.glob(f"phase09-ablation-*-v1/{label}.json")
            ctrl=json.loads(meta.read_text())
            source[meta.name]=digest(meta)
            delay,gain=DESIGN[label]
            settings=ctrl["settings"]
            assert (settings.get("delay",0),settings.get("kv",1))==(delay,gain)
            assert not delay or settings["arm_only"]
            assert len(ctrl["episodes"])==5 and ctrl["weights"]["bc"]["epoch"]==8
            params[label]=ctrl["weights"]["bc"]["sha256"]
            goal=np.clip(before,ctrl["lower_rad"][:5],ctrl["upper_rad"][:5])
            expected=np.vstack([np.tile(q[0],(delay,1)),goal])[:len(u)]
            np.testing.assert_allclose(expected,u,rtol=0,atol=1e-6)
            # Check absolute target spectrum before the MuJoCo range limit.
            freq,cmd=power(before)
            row["target_peak_hz"]=float(freq[cmd.argmax()])
            first[label,seed]=q[:301]
            groups["first10"][label][seed]=measure(q[:301])[0]
        groups["closed"][label][seed]=row
        spectra[label].append(spec)
        for t in range(0,1440,360):
            part=measure(q[t:t+361])[0]
            windows.append(dict(label=label,seed=seed,start_s=t/FPS,**part))
    assert len(set(params.values()))==1 and set(groups["closed"])==set("ABCDEFGJ")
    for rows in groups["closed"].values():
        assert tuple(sorted(rows))==SEEDS
    # Verify the time alignment of the 5 open-loop references before comparing spectra.
    for label in ("real",*DESIGN):
        path=match/f"replay_{label}.csv.gz"
        source[path.name]=digest(path)
        data=np.loadtxt(path,delimiter=",",skiprows=1)
        if label=="real":
            refs=data[:,:14]
            np.testing.assert_allclose(data[:,14:20],refs[:,2:8],atol=1e-8)
        assert np.array_equal(data[:,:14],refs)
        assert np.array_equal(np.unique(data[:,0]),np.arange(5))
        for episode in range(5):
            rows=data[data[:,0]==episode]
            np.testing.assert_allclose(rows[:,1],np.arange(len(rows))/FPS,atol=1e-8)
            groups["open"][label][episode]=measure(rows[:,14:19])[0]
    if masked:
        for label in DESIGN:
            path=masked/f"mask_{label}.json"
            report=json.loads(path.read_text())
            source[path.name]=digest(path)
            assert report["weights"]["bc"]["sha256"]==params[label]
            assert report["fps"]==FPS and report["steps"]==300
            settings=report["settings"]
            assert report["label"]=="mask_"+label and settings["mask_arm_history"]
            assert report["substeps"]==20 and (not DESIGN[label][0] or settings["arm_only"])
            assert (settings.get("delay",0),settings.get("kv",1))==DESIGN[label]
            assert [r["seed"] for r in report["episodes"]]==list(SEEDS)
            for entry in report["episodes"]:
                seed=entry["seed"]
                q=np.array(entry["q_arm_rad"])
                assert q.shape==(301,5)
                # First prediction is paired, since all historical displacements start at zero.
                np.testing.assert_allclose(first[label,seed][:2],q[:2],atol=1e-6,rtol=0)
                row=measure(q)[0]
                np.testing.assert_allclose(row["accel_rms"],entry["arm_accel"])
                groups["mask10"][label][seed]=row
    return groups,source,windows,spectra


def write_rows(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
                              lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def chart(group,spectra,summary):
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.3),layout="constrained")
    ax=axes[0,0]
    f=np.fft.rfftfreq(48*FPS,1/FPS)
    for k in "ACEGF":
        normalized=np.stack([x/x.sum() for x in spectra[k]]).mean(0)*100
        ax.semilogy(f[1:],normalized[1:],lw=1.2,label=k,color=COLORS[k])
    ax.set(title="Closed loop   |   48 s per seed",xlabel="Arm velocity frequency (Hz)",
           ylabel="Mean power per bin (%)",xlim=(0,10),ylim=(1e-5,100))
    ax.axvspan(*BAND,color="#adb2b8",alpha=.25)
    ax.legend(ncol=5,fontsize=8)
    ax=axes[0,1]
    for k0,k1,name in (("A","G","Stock kv"),("C","F","4 × kv")):
        y=np.array([[group["closed"][k][seed]["accel_rms"] for seed in SEEDS] for k in (k0,k1)])
        ax.plot([0,3],y,lw=.85,color=COLORS[k1],alpha=.35)
        ax.plot([0,3],y.mean(1),"o-",lw=2,color=COLORS[k1],label=f"{name}  ({k0} → {k1})")
    ax.set(title="Matched controller changes   |   5 layouts",ylabel="Acceleration RMS (rad/s²)",
           xlabel="Added arm command delay (frames)",xticks=[0,3],ylim=(0,62))
    ax.legend(fontsize=9)
    ax=axes[1,0]
    for i,(key,name) in enumerate((("open","Recorded commands"),("closed","Closed loop"))):
        ax.bar(np.arange(4)+(.18 if i else -.18),[summary[key][k]["high_pct"] for k in "ACGF"],
               .35,label=name,color=["#86bdc4","#43596d"][i])
    ax.set(xticks=range(4),xticklabels=list("ACGF"),ylabel="Power at ≥5 Hz (%)",ylim=(0,100),
           title="Open and closed loop   |   Different scenes")
    ax.legend(fontsize=9)
    ax=axes[1,1]
    if "mask10" in group:
        for i,(key,name) in enumerate((("first10","Normal history"),("mask10","Arm history masked"))):
            values=[summary[key][k]["band_rms"] for k in "ACGF"]
            ax.bar(np.arange(4)+(.18 if i else -.18),values,.35,label=name,color=["#43596d","#d0873a"][i])
        ax.set(xticks=range(4),xticklabels=list("ACGF"),ylabel="Band RMS (rad/s)",
               title="5.75–6.25 Hz   |   First 10 s, matched scenes")
        ax.legend(fontsize=9)
    else:
        ax.set_visible(False)
    fig.suptitle("SO-101     /     BC 8 epochs     /     30 Hz     /     Arm joints only",fontsize=14)
    fig.savefig(FIG,dpi=140)
    plt.close(fig)


def main(manifest,case,match,masked):
    groups,source,windows,spectra=archived(manifest,case,match,masked)
    summary={}
    all_rows=[]
    for group,labels in groups.items():
        summary[group]={}
        for label,runs in labels.items():
            summary[group][label]=pooled(list(runs.values()))
            all_rows.extend(dict(group=group,condition=label,seed_or_episode_index=key,**row)
                            for key,row in runs.items())
    effects={k:contrast(v) for k,v in groups.items() if k!="open"}
    report=dict(source=digest(Path(__file__)),inputs=source,fps=FPS,axes=AXES,band_hz=BAND,
                threshold_hz=5,layouts=SEEDS,numpy=np.__version__,matplotlib=matplotlib.__version__,
                summary=summary,paired=effects)
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.parent.mkdir(exist_ok=True,parents=True)
    write_rows(OUT/"per_run.csv",all_rows)
    write_rows(OUT/"windows.csv",windows)
    (OUT/"spectrum.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    chart(groups,spectra,summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("case",type=Path,help="Folder containing A_seed_* from ablation-ab/1")
    parser.add_argument("match",type=Path,help="Folder containing replay_*.csv.gz from match/1")
    parser.add_argument("--masked",type=Path,help="Folder with the four delay-mask results")
    args=parser.parse_args()
    main(args.manifest,args.case,args.match,args.masked)
