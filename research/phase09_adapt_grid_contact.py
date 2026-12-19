"""Post-hoc 9r diagnostics on the 50 jaw commands. Never used to select candidates."""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from phase09_adapt_archive import FIG,OUT,read
from phase09_domain_report import write


def histories(tags):
    steps = defaultdict(list)
    for tag in tags:
        for r in read(OUT/f"grid_{tag}_steps.csv"):
            if r["start"]=="jaw" and int(r["applied"]):
                steps[r["track"]].append(r)
    return steps


def describe(rows, steps):
    for r in rows:
        if not r["policy"].endswith("_jaw"):
            continue
        actions = steps.get(r["track"],[])
        data = dict(seed=r["seed"],policy=r["policy"],applied=len(actions),reason=r["reason"],
                    any_bilateral=int(r["bilateral"]),approved=int(r["gate"]),hold=int(r["hold"]),
                    complete=int(r["complete"]))
        if actions:
            assert len(actions)==int(r["learned"])
            gap,cmd,ref,left,right = [np.array([float(v[f]) for v in actions]) for f in
                                     ("gap_mm","jaw_cmd","reference_cmd","left","right")]
            both = np.minimum(left,right)>=.15
            contacts = np.flatnonzero(both)
            full = len(actions)==50
            data.update(min_gap_mm=gap.min(),end_gap_mm=gap[-1],reopened_mm=gap[-1]-gap.min(),
                        end_rad=cmd[-1],reference_rad=ref[-1],
                        command_rmse_deg=np.sqrt(np.mean(np.rad2deg(cmd-ref)**2)),
                        pad_frames=int(both.sum()),last_three=int(both[-3:].sum()) if full else None,
                        last_pad_frame=int(contacts[-1]) if len(contacts) else None)
        yield data


def figure(steps):
    fig,axes = plt.subplots(2,2,figsize=(10,6),sharex=True,sharey="row",layout="constrained")
    methods = [("act_full_17","ACT transfer (17)", "#c46318"), ("bc_vision_5","BC vision transfer (5)","#047969"),
               ("diffusion_scratch_17","Diffusion scratch (17)","#415a9a")]
    for col,seed in enumerate((3302000,3302002)):
        axes[0,col].set_title(f"Development scene {seed}")
        for label,name,color in methods:
            series = steps[f"narrow_{seed}_{label}_43_jaw"]
            assert len(series)==50
            t = np.arange(1,51)/30
            axes[0,col].plot(t,[float(v["gap_mm"]) for v in series],label=name,color=color,lw=1.8)
            axes[1,col].plot(t,[min(float(v["left"]),float(v["right"])) for v in series],color=color)
        for ax in axes[:,col]:
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
            ax.axvspan(47/30,50/30,color="#777777",alpha=.11)
        axes[0,col].axhline(28,ls=":",color="#555555")
        axes[1,col].axhline(.15,ls=":",color="#555555")
        axes[1,col].set_xlabel("Time after handoff (s)")
    axes[0,0].set_ylabel("Measured gap (mm)")
    axes[1,0].set_ylabel("Weaker pad load (N)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center", ncols=3,frameon=False)
    fig.suptitle("Does contact persist?    /    shaded: final three frames",fontweight="bold")
    fig.savefig(FIG/"grid_contact.png",dpi=150)
    plt.close(fig)


def analyze(tags,split):
    rows = [r for tag in tags for r in read(OUT/f"grid_{tag}_trials.csv")]
    steps = histories(tags)
    data = list(describe(rows,steps))
    write(OUT,f"grid_{split}_contact.csv",data)
    if split=="dev":
        figure(steps)


if __name__=="__main__":
    analyze(["dev"],"dev")
    if all((OUT/f"grid_{t}_trials.csv").exists() for t in "abc"):
        analyze("abc","test")
