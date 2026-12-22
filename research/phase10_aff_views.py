"""Sensor-only independent view proposals. No task action or object truth."""
from time import perf_counter
import numpy as np
from phase09_gates_control import aligned, view, motion, cam, fb, Stop, VETO
from phase09_withdraw_policy import Integrated

OFFSETS = dict(top=0.,minus=-.17,plus=.17,near_minus=-.085,near_plus=.085,
               far_minus=-.23,far_plus=.23)
FIXED = ('top','fusion','minus','plus')
ACTIONS = FIXED+tuple(OFFSETS)[3:]+('wrist_support',)


def describe(robot, packet, status):
    # Same order, normalization and veto flag as phase10_env.observation.
    q,v,_,tcp,quat=robot
    pts,hidden=view.points(packet)
    planes=[]
    for lo,hi in ((.043,.055),(.024,.032)):
        p=pts[(pts[:,2]>lo)&(pts[:,2]<hi)]
        planes.extend([len(p)/1000,*(p[:,:2].mean(0)*4 if len(p) else (0.,0.))])
    x=np.r_[q,v,tcp,quat,status=='clear',hidden/49152,planes,status=='occluded',
            status=='uncertain',status in VETO-{'blocked_view'}].astype('f')
    assert x.shape==(30,) and np.isfinite(x).all()
    return x


def inspect(t,r,model,s,packets,option,initial):
    tic=perf_counter()
    keys=['top'] if option=='top' else ['top','minus','plus']
    if option not in FIXED:
        keys.append(option)
    selected=''
    b,xyz=None,None
    if initial in VETO:
        why='bin_'+initial
    elif not all(aligned(packets[k][0],OFFSETS[k]) for k in keys if k in OFFSETS):
        why='calibration'
    elif any(packets[k][1][1] in VETO for k in keys):
        why='bin_conflict'
    else:
        if option=='top':
            b,status=packets['top'][1]
            selected='top'
        else:
            pooled,info=view.fuse(packets,keys)
            status=info['why']
            if pooled:
                b=pooled[1][0]
                selected=info['selected']
                if packets['top'][1][1]=='clear' and not view.hidden_rays(packets['top'][0],b):
                    selected='top'
                if option in OFFSETS and packets[option][1][1]=='clear':
                    selected=option
        why='bin_'+status
        if b is not None and status=='clear':
            with view.shift(t,OFFSETS[selected]):
                obs,items,code=cam.servo.initial(t,r,model,s,'block')
                if obs is None and code=='scene':
                    obs,items,code=Integrated().review(t,r,model,s,b,items)
                if obs is not None and len(items)==2 and any(o.class_name==b.name for o in items):
                    xyz=obs.item.position.copy()
                    why='ok'
                else:
                    why='target_'+code
    found=bool(b is not None and b.status=='clear')
    return dict(selected=selected,reason=why,found=int(found),confirmed=int(xyz is not None),
                target=xyz,bin_xy=b.center if found else None,bin_class=b.name if found else None,
                uncertainty=b.uncertainty if found else None,keys=keys,
                ms=1000*(perf_counter()-tic)+sum(packets[k][4] for k in keys))


def previews(t,p,packet):
    q=fb.Robot.read(t)
    optimal=view.choose(packet,(-1.4,1.4))
    for name,yaw,shoulder in [('minus_turn',-1.4,0.),('plus_turn',1.4,0.),
                               ('adapt_turn',optimal/2,0.),('shoulder',0.,-.18)]:
        u=motion.yaw_path(q,yaw)
        if shoulder:
            u[:-7,1]+=motion.arm.ramp(len(u)-7)*shoulder
            u[-7:,1]+=shoulder
        row=dict(action=name,yaw=yaw,shoulder=shoulder,seconds=len(u)/30,issued=0,success=None)
        try:
            row['reason']=motion.preview(p,q,u,row,packet)
        except Stop as e:
            row['reason']=str(e)
        yield row
