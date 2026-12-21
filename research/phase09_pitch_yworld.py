"""9y. Sensor-only evidence. Retain unknown and stale occupancy, never grant clearance."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Scene:
    tracks: dict = field(default_factory=dict)
    hazards: set = field(default_factory=set)
    observations: int = 0
    stamp: float = -1.

    def update(self, items, destination, stamp, orphan=0, camera="top"):
        self.observations+=1
        if not np.isfinite(stamp) or stamp<self.stamp:
            self.hazards.add("out_of_order")
        if self.stamp>=0. and stamp-self.stamp>.2:
            self.hazards.add("stale")
        self.stamp=stamp
        if orphan:
            self.hazards.add("unknown_occupancy")
        roles=[x.class_name for x in items]
        if sorted(roles)!=sorted(["block",destination]):
            self.hazards.add("identity")
        for key,item in self.tracks.items():
            if key not in roles:
                item["state"]="Lost"
                self.hazards.add("missing")
        for x in items:
            role=x.class_name
            pos=np.asarray(x.position,float)
            size=np.asarray(x.dimensions,float)
            valid=(pos.shape==(3,) and size.shape==(3,) and np.isfinite(np.r_[pos,size,x.confidence]).all()
                   and (size>0).all() and x.uncertainty_mm is not None and 0<=x.uncertainty_mm<=10)
            if not valid:
                self.hazards.add("unknown_geometry")
            key=role if roles.count(role)==1 else f"{role}/{x.object_id}"
            record=self.tracks.setdefault(key,dict(identity=key,name=role,ids=[],history=[],first=stamp))
            state={"visible":"Confirmed","uncertain":"Uncertain","occluded":"Occluded"}.get(x.status,"Unknown")
            if not valid or state!="Confirmed":
                self.hazards.add("unverified")
            if x.confidence<.75 or x.streak<3 or (role=="block" and not x.confirmed):
                state="Reobservation Required"
                self.hazards.add("incomplete")
            # Reprojection changes frame-local IDs. Associate views only for one-to-one roles.
            if record["ids"] and record["camera"]==camera and record["ids"][-1]!=x.object_id:
                self.hazards.add("id_changed")
            record["camera"]=camera
            if record["history"] and valid:
                if max(np.linalg.norm(pos-old) for old in record["history"])>.004:
                    state="Lost"
                    self.hazards.add("moved")
            record["history"].append(pos.copy())
            record["ids"].append(int(x.object_id))
            if valid:
                cov=np.eye(3)*(x.uncertainty_mm/1000)**2
                if len(record["history"])>1:
                    cov+=np.cov(np.asarray(record["history"]).T)
            else:
                cov=None
            record.update(position=pos,dimensions=size,orientation=x.orientation,state=state,
                bbox=x.bbox,last_seen=stamp,confidence=x.confidence,distribution=None,
                covariance_proxy=cov,visible=x.status=="visible",occlusion_fraction=None,
                verified_target=role=="block" and x.confirmed,destination=role==destination,
                risk="unresolved" if self.hazards else "path_check_required",graspable=None)
        return not self.hazards

    def ready(self,now,count):
        return bool(not self.hazards and self.observations>=count and 0<=now-self.stamp<=.2
                    and len(self.tracks)==2 and all(x["state"]=="Confirmed" for x in self.tracks.values()))

    def report(self):
        return dict(objects=list(self.tracks.values()),unknown=sorted(self.hazards),frames=self.observations)


def need(reason):
    if reason.startswith(("target","anchor")):
        return "target_identity"
    if reason.startswith(("bin","blind")):
        return "bin_rim_and_floor"
    if reason.startswith(("path","initial_interference","tamp","transfer")):
        return "swept_volume"
    return None


def view_score(coverage,points,uncertainty_mm,travel,verified):
    """Order already checked views. Ineligible geometry is never scored."""
    vals=np.array([coverage,points,uncertainty_mm,travel])
    if not verified or not np.isfinite(vals).all() or min(vals)<0 or coverage>1:
        return None
    return float(.5*coverage+.2*min(1,points/500)+.3/(1+uncertainty_mm/4)-.1*travel)
