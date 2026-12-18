"""9o / 9p frozen layout protocol. This file has no IK, perception or policy dependencies."""
from dataclasses import dataclass
import numpy as np
from phase09_randomized import HISTORICAL, RESERVED, archived

POLICIES = ("fsm", "act", "goal", "goal_history")
START = {"oA":3111000, "oB":3112000, "oC":3113000, "oD":3114000,
         "pA":3121000, "pB":3122000}
SHAPES = ("round_bin","square_bin")
LEGACY = ("3a","3b")


def jobs(batch):
    if batch == "positions":
        return [(k,s) for k,start in START.items() if k.startswith("o")
                for s in range(start,start+30)] + [(k,s) for k in LEGACY for s in HISTORICAL]
    if batch not in ("paired1","paired2"):
        raise ValueError(batch)
    # Each paired job includes all four controllers. Keep one pair of bin shapes together.
    return [(k,START[k]+i) for i in range(30) for k in ("pA","pB")
            if (i//2+int(k=="pB"))%2==int(batch[-1])-1]


@dataclass(frozen=True)
class Scene:
    shape: str
    cube: tuple
    dest: tuple
    attempts: int
    others: tuple = ()

    def props(self,prop):
        return [prop("block",self.cube[:2],0,self.cube[2]),
                prop(self.shape,self.dest[:2],1,self.dest[2]),
                *(prop(n,(x,y),{"glasses":5,"can":1,"brick":3}[n],a)
                  for n,x,y,a in self.others)]


def reject(c,b,shape):
    # Inscribed workspace test using outer bounding discs over all allowed yaws.
    radius = .105 if shape=="round_bin" else .139
    for xy,r in ((c,.020),(b,radius)):
        if np.any(abs(xy-[.12,0])+r>[.43,.405]):
            return "table"
    if np.linalg.norm(b-c) < radius+.020+.015:
        return "overlap_margin"
    return ""


def scene(group,seed,source=None):
    if seed in RESERVED:
        raise ValueError("reserved")
    if group in LEGACY:
        raw = archived(seed,cube_only=group=="3a",**({"source":source} if source else {}))
        cube, = (item[1:] for item in raw.items if item[0]=="block")
        return Scene("round_bin",cube,raw.bin_pose,1,tuple(i for i in raw.items if i[0]!="block"))
    if not START[group]<=seed<START[group]+30:
        raise ValueError("outside frozen split")
    shape = SHAPES[seed%2]
    rng = np.random.default_rng(seed)
    c = [.177,.150]+rng.uniform(-.005,.005,2)
    b = [.112,-.229]+rng.uniform(-.008,.008,2)
    yaw = rng.uniform(-.12,.12)

    def draw(lo,hi):
        angle = rng.uniform(-1.28,1.28)
        return rng.uniform(lo,hi)*np.array([np.cos(angle),np.sin(angle)])

    for attempt in range(1,201):
        if group in ("oB","oD","pB"):
            c = draw(.172,.276)
        if group in ("oC","oD","pB"):
            b = draw(.177,.248)
        if not reject(c,b,shape):
            return Scene(shape,(*c,0.),(*b,yaw),attempt)
    raise RuntimeError(f"No physically admissible sample for {group} {seed}")
