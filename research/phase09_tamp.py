"""9t. Finite, immutable search nodes. Sensor observations in, proposed orders out.
No actuator API. Only independently checked capabilities can be committed by an executor.
"""
from dataclasses import dataclass, replace, asdict
from heapq import heappush,heappop
from math import hypot,cos,sin,pi
from time import perf_counter

ACTIONS={
 "Observe":("calibrated","new_observation","missing"),
 "Reobserve":("safe_view","updated_tracks","blind"),
 "SelectTarget":("unique_track","selected","identity"),
 "SelectGrasp":("supported_shape","axis","grasp"),
 "MoveToPreGrasp":("clear_approach","arrived","path"),
 "Pick":("empty_hand_verified_id_and_lift_route","bilateral","contact"),
 "Lift":("bilateral","held","slip"),
 "Transport":("held_and_path","above_destination","blocked"),
 "Place":("free_patch","supported","support"),
 "Release":("stable_support","hand_empty","sticky"),
 "Retract":("detached","clear","recontact"),
 "MoveObstacle":("movable_blocks_goal","access","not_permitted"),
 "PlaceTemporary":("clear_buffer","on_table","unstable"),
 "Regrasp":("stable_and_reidentified","new_axis","lost_track"),
 "RestoreObstacle":("original_free","restored","occupied"),
 "VerifyGoal":("known_load","confirmed","uncertain"),
 "ReturnHome":("empty_and_safe","home","timeout"),
 "Replan":("changed_and_safe","new_plan","budget")}


@dataclass(frozen=True)
class Body:
    key: str
    kind: str
    position: tuple
    radius: float
    height: float
    yaw: float=0.
    confidence: float=1.
    uncertainty: float=0.
    visible: bool=True
    movable: bool=False
    graspable: bool=False
    goal: bool=False
    support: str="table"
    history: tuple=()


@dataclass(frozen=True)
class Scene:
    objects: tuple
    bin_xy: tuple
    buffers: tuple
    verified: bool=True
    holding: str=""
    known_load: bool=False
    revision: int=0

    def graph(self):
        return dict(objects=[asdict(x) for x in self.objects],OnTable=[x.key for x in self.objects if x.support=="table"],
            Inside=[x.key for x in self.objects if x.support=="bin"],Holding=self.holding,HandEmpty=not self.holding,
            Graspable=[x.key for x in self.objects if x.graspable],Movable=[x.key for x in self.objects if x.movable],
            Fixed=[x.key for x in self.objects if not x.movable]+["bin","table","base"],
            FreeRegion=self.buffers,Placed=[x.key for x in self.objects if x.support=="bin"],
            Occluding=None,GoalSatisfied=all(x.support=="bin" for x in self.objects if x.goal) and any(x.goal for x in self.objects))

    def update(self,observed,held="",held_valid=False):
        if held and (not held_valid or held not in {x.key for x in self.objects}):
            raise ValueError("lost contact")
        current={x.key:x for x in observed}
        if len(current)!=len(observed) or not set(current)<=set(o.key for o in self.objects):
            raise ValueError("identity ambiguous")
        updated=[]
        for old in self.objects:
            x=current.get(old.key)
            if x and x.kind!=old.kind:
                raise ValueError("identity changed")
            if old.key==held:
                x=replace(old,support="hand")
            if not x:
                x=replace(old,visible=False,support="unknown")
            updated.append(replace(x,movable=old.movable,goal=old.goal,history=old.history+(old.position,)))
        return replace(self,objects=tuple(updated),holding=held,verified=all(x.visible for x in updated),revision=self.revision+1)


def distance(x,y):
    return hypot(x[0]-y[0],x[1]-y[1])


def segment_distance(p,a,b):
    x,y=b[0]-a[0],b[1]-a[1]
    t=min(1.,max(0.,((p[0]-a[0])*x+(p[1]-a[1])*y)/max(1e-12,x*x+y*y)))
    return distance(p,(a[0]+x*t,a[1]+y*t))


def blockers(items,index,src,end,axis,via=None):
    """Swept pad fingers plus payload along a candidate above-table path, metric planar screen."""
    obj=items[index]
    unit=cos(axis),sin(axis)
    pads=[(src[0]+k*unit[0],src[1]+k*unit[1]) for k in (-.028,.038)]
    for i,other in enumerate(items):
        if index==i or other.support=="hand":
            continue
        pos=other.position
        uncertainty=other.uncertainty+obj.uncertainty
        bound=other.radius+uncertainty+.012
        if min(segment_distance(pos,*pads)-.010,distance(pos,src)-obj.radius)<bound:
            yield other.key,"entry"
        elif distance(pos,end)<bound+obj.radius:
            yield other.key,"place"
        elif other.height+.008>.05:
            via=via or end
            if min(segment_distance(pos,src,via),segment_distance(pos,via,end))<bound+obj.radius:
                yield other.key,"carry"


def priority(key,o,scene,index):
    if key=="specified":
        return index
    if key=="nearest":
        return hypot(*o.position[:2])
    if key=="grasp":
        return -o.confidence+o.uncertainty
    if key=="largest":
        return -o.radius
    return distance(o.position,scene.bin_xy)


def search(scene,check,record,algorithm="P4",mode="F",budget=48,order="cost",buffer="B4",restore=False):
    """Finite macro-action search with an optional geometry callback and explicit untested labels."""
    tic=perf_counter()
    root=record("query",goal=[x.key for x in scene.objects if x.goal],graph=scene.graph(),algorithm=algorithm,
                mode=mode,budget=budget,order=order,buffer=buffer,restore=restore)
    count=back=0
    heap=[]
    solutions=[]
    def result(reason):
        found=min(solutions,key=lambda x:x[0]) if solutions else None
        info=dict(status=reason,expanded=count,backtracked=back,open=len(heap),alternatives=len(solutions),
                  cost=found[0] if found else None,plan=found[1] if found else [],ms=(perf_counter()-tic)*1000)
        record("event",root,**info)
        return info
    if not scene.verified or scene.holding or not any(x.goal for x in scene.objects):
        return result("incomplete_observation")
    if not all(x.visible for x in scene.objects):
        return result("occluded")
    orig=scene.objects
    initial=tuple((x.position,x.support,-1) for x in orig)
    best={initial:0.}
    serial=0
    heappush(heap,(0.,serial,root,initial,0.,()))
    while heap and count<budget:
        _,_,parent,state,g,path=heappop(heap)
        if g>best[state]:
            continue
        count+=1
        items=tuple(replace(o,position=pos,support=support) for o,(pos,support,_) in zip(orig,state))
        targets=[i for i,x in enumerate(items) if x.goal and x.support!="bin"]
        ordered=sorted(targets,key=lambda i:priority(order,items[i],scene,i))
        resets=[i for i,x in enumerate(items) if not x.goal and x.support=="buffer"] if restore else []
        if not targets and not resets:
            solutions.append((g,path))
            record("alternative",parent,actions=path,cost=g)
            if algorithm in ("P0","P1","P2") or mode in ("A","B"):
                break
            continue
        movable=set()
        pending=ordered[:] if ordered else resets[:]
        if order!="cost" or mode in ("A","B") or algorithm in ("P0","P1"):
            pending=pending[:1]
        options=[]
        while pending:
            i=pending.pop(0)
            x=items[i]
            role="deliver" if x.goal else "restore" if not ordered else "relocate"
            ends=[scene.bin_xy] if x.goal else [orig[i].position] if role=="restore" else list(scene.buffers)
            if role=="deliver" and any(z.support=="bin" for z in items):
                ends=[(scene.bin_xy[0]+dx,scene.bin_xy[1]) for dx in (-.055,.055)]
            if x.goal and mode in ("E","F") and x.support=="table" and algorithm!="P0":
                ends+=list(scene.buffers)
            slots=[v for v in ends if v in scene.buffers]
            if buffer!="B4" and slots:
                def metric(v):
                    if buffer=="B0":
                        return scene.buffers.index(v)
                    travel=distance(x.position,v)
                    if buffer=="B1":
                        return travel
                    if buffer=="B2":
                        return -min((distance(v,y.position)-y.radius for y in items if y!=x),default=0.)
                    return travel+distance(v,scene.bin_xy if x.goal else orig[i].position)
                ends=[v for v in ends if v not in slots]+[min(slots,key=metric)]
            for end in ends:
                temp=x.goal and end in scene.buffers
                action="stage" if temp else "regrasp" if x.goal and x.support=="buffer" else role
                for a in range(1 if algorithm=="P0" or mode=="A" else 4):
                    angle=x.yaw+a*pi/2
                    for via in ([None,(.26,.03)] if algorithm in ("P4","P6") and mode!="A" else [None]):
                        conflict=list(blockers(items,i,x.position,end,angle,via))
                        reason=""
                        if not x.movable or not x.graspable:
                            reason="permission"
                        elif action=="regrasp" and a==state[i][2]:
                            reason="same_axis"
                        elif conflict:
                            reason="blocked"
                            if mode in ("D","F") and algorithm!="P0":
                                for k,_ in conflict:
                                    j=next(j for j,o in enumerate(items) if o.key==k)
                                    if j not in movable and items[j].movable and not items[j].goal and items[j].support=="table":
                                        pending.append(j)
                                        movable.add(j)
                        if not reason:
                            reason=check(x,end,angle,via)
                        dist=distance(x.position,end) if via is None else distance(x.position,via)+distance(via,end)
                        cost=1+dist+.2*(1-x.confidence)+.04*(via is not None)
                        edge=dict(action=action,key=x.key,axis=a,angle=angle,to=end,via=via,cost=cost)
                        node=record("candidate",parent,status="rejected" if reason else "feasible",depth=len(path)+1,
                                    edge=edge,reason=reason,blocking=conflict,g=g+cost)
                        if reason:
                            back+=1
                            continue
                        new=list(state)
                        support="bin" if action in ("deliver","regrasp") else "table" if action=="restore" else "buffer"
                        new[i]=(end,support,a)
                        left=sum(o.goal and next_state[1]!="bin" for o,next_state in zip(orig,new))
                        score=(len(path)+1 if algorithm=="P2" else g+cost+left)
                        options.append((score,node,tuple(new),g+cost,path+(edge,),left))
        if algorithm in ("P0","P1") or mode in ("A","B"):
            options=options[:1]
        for score,node,new,cost,next_path,left in options:
            if best.get(new,float("inf"))<=cost:
                record("event",node,reason="dominated")
                continue
            serial+=1
            best[new]=cost
            child=record("node",node,state=new,g=cost,h=left,priority=score,index=serial,status="frontier")
            heappush(heap,(score,serial,child,new,cost,next_path))
    return result("found" if solutions else "budget" if heap else "exhausted")


class Replanner:
    def __init__(self,cap=2):
        self.cap=cap
        self.visited=set()

    def handle(self,scene,reason,solve):
        if scene.holding or reason in ("slip","one_pad","lost_id","overload","regrasp_failure","unknown_support"):
            return "safe_stop"
        key=(scene.objects,scene.buffers,scene.bin_xy,reason)
        if not scene.verified or key in self.visited or len(self.visited)>=self.cap:
            return "safe_stop"
        self.visited.add(key)
        return solve(scene)
