"""Phase 9o scene specification and plots. No policy or motion generation."""
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from phase09_objects import ITEMS, HALF, BIN_RADIUS

ROOT = Path(__file__).resolve().parents[1]
PICK = ROOT / "results/phase09-pick-v3/pick.json"
HISTORICAL = (11, 23, 37, 53, 71)
# Reservation only. No layouts drawn before the final protocol is frozen.
RESERVED = range(3101000, 3101100)
CUBE_MM = (177, 150)
BIN_MM = (112, -229)


@dataclass(frozen=True)
class Layout:
    """Scene construction only. Planar poses are x, y (m) and yaw (rad)."""
    seed: int
    bin_pose: tuple[float, float, float]
    items: tuple[tuple[str, float, float, float], ...]


def archived(seed: int, *, cube_only: bool, source=PICK) -> Layout:
    """Project the archived layout without resampling. Discard Oracle release targets."""
    if seed not in HISTORICAL:
        raise ValueError("Only the five historical development seeds are available")
    data = json.loads(Path(source).read_text())
    if tuple(data["items"]) != ITEMS:
        raise ValueError("Object order differs from the archived schema")
    scene, = [e["scene"] for e in data["episodes"] if e["scene"]["seed"] == seed]
    items = []
    for name,(x,y) in zip(ITEMS, scene["objects_xy"], strict=True):
        if not cube_only or name == "block":
            items.append((name,x,y,math.atan2(y,x)))
    x,y = scene["bin_xy"]
    return Layout(seed,(x,y,scene["bin_yaw"]),tuple(items))


def geometry():
    """Distance to the nominal 9n positions. No inference or reachability claim."""
    for seed in HISTORICAL:
        scene = archived(seed, cube_only=True)
        cube = [1000*v for v in scene.items[0][1:3]]
        goal = [1000*v for v in scene.bin_pose[:2]]
        yield dict(seed=seed,cube_x_mm=cube[0],cube_y_mm=cube[1],bin_x_mm=goal[0],
                   bin_y_mm=goal[1],cube_to_bin_mm=math.dist(cube,goal),
                   cube_shift_mm=math.dist(cube,CUBE_MM),bin_shift_mm=math.dist(goal,BIN_MM))


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    from matplotlib import font_manager
    import numpy as np

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": next(n for n in ["Noto Sans CJK KR","Noto Sans CJK JP",
        "NanumGothic","DejaVu Sans"] if n in fonts), "axes.unicode_minus": False,
        "text.color": "#142E46", "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2,3,figsize=(13,8.6),sharex=True,sharey=True)
    colors = ("#354966","#EE692C","#197AB3","#D9A800")
    for ax, seed in zip(axs.flat, (None,*HISTORICAL), strict=True):
        ax.set(aspect="equal", xlim=(-100,410), ylim=(-355,355))
        ax.set_title("9n    큐브와 통 중심의 변동 범위" if not seed else f"9c    Seed {seed}",loc="left",weight="bold")
        ax.plot(0,0,"+",color="#7D8997",ms=10)
        ax.set_axisbelow(True)
        ax.grid(alpha=.15)
        if not seed:
            ax.add_patch(Rectangle(np.array(CUBE_MM)-5,10,10,color=colors[1]))
            ax.add_patch(Rectangle(np.array(BIN_MM)-8,16,16,color="#008375"))
            ax.text(155,148,"±5 mm",ha="right")
            ax.text(140,-230,"±8 mm")
            continue
        scene=archived(seed,cube_only=False)
        x,y,_ = scene.bin_pose
        ax.add_patch(Circle((1000*x,1000*y),1000*BIN_RADIUS,fc="#DCF3EF",ec="#008375"))
        for i,(_,x,y,a) in enumerate(scene.items):
            xy=np.array([x,y])*1000
            half=HALF[i,:2]*1000
            if ITEMS[i]=="can":
                patch=Circle(xy,half[0],color=colors[i])
            else:
                patch=Rectangle(xy-half,*half*2,angle=np.degrees(a),rotation_point="center",
                                color=colors[i],alpha=.88)
            ax.add_patch(patch)
    fig.suptitle("Phase 9o    같은 좌표에서 주변 물체의 영향을 분리하는 재현 계획",x=.055,ha="left",fontsize=17,weight="bold")
    fig.text(.055,.025,"로봇 기준 X·Y (mm)     + 베이스     초록 원은 통 내부, 남색은 안경 외접 상자, 주황은 큐브, 파랑은 원통, 노랑은 블록이다.     9c 보관 좌표만 사용했다.")
    fig.tight_layout(rect=(.025,.05,.99,.94))
    folder = ROOT / "figures/phase09/randomized"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/"layouts.png",dpi=140)
    plt.close(fig)
    out = ROOT / "results/phase09-randomized-plan"
    out.mkdir(parents=True,exist_ok=True)
    rows = list(geometry())
    with (out/"historical.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    draw()
