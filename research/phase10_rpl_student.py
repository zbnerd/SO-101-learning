"""Offline field-observable interface. No simulator, command transport or execution permission."""
import numpy as np


def causal_index(timestamps,now_s,*,latency_s,max_age_s):
    """Choose an already available past observation. Missing evidence is not a zero sample."""
    t=np.asarray(timestamps,float)
    if (not np.isfinite([now_s,latency_s,max_age_s]).all() or latency_s<0 or max_age_s<0 or
            t.ndim!=1 or not np.isfinite(t).all() or np.any(np.diff(t)<=0)):
        raise ValueError("Invalid sensor timing")
    i=int(np.searchsorted(t,now_s-latency_s,side="right"))-1
    if i<0 or now_s-t[i]>max_age_s:
        raise ValueError("Missing or stale sensor")
    return i


def observe(frame,now_s,*,max_age_s,max_skew_s,depth=False):
    """Unbatched window. q is calibrated joint position, radians. Depth is optional metres."""
    names={"rgb","rgb_time","q","q_time","task_id"}
    if depth:
        names.update({"depth_m","depth_time"})
    if set(frame)!=names:
        raise ValueError("Unexpected or missing policy fields")
    q=np.asarray(frame["q"])
    t=np.asarray(frame["q_time"],float)
    rgb=np.asarray(frame["rgb"])
    if (q.ndim!=2 or q.shape[1]!=6 or len(q)<2 or len(q)!=len(t) or
            not np.isfinite(q).all() or not np.issubdtype(q.dtype,np.floating) or
            rgb.shape!=(96,128,3) or rgb.dtype!=np.uint8 or not rgb.any()):
        raise ValueError("Invalid sensor packet")
    task=frame["task_id"]
    if type(task) is not int or task<0:
        raise ValueError("Unregistered task format")
    times=[t[-1],float(frame["rgb_time"])]
    if depth:
        z=np.asarray(frame["depth_m"])
        if z.shape!=rgb.shape[:2] or not np.isfinite(z).all() or np.any(z<=0):
            raise ValueError("Missing aligned depth")
        times.append(float(frame["depth_time"]))
    if not np.isfinite(max_skew_s) or np.ptp(times)>max_skew_s or t[-1]-t[-2]>max_age_s:
        raise ValueError("Unaligned sensors")
    for series in (t,*([v] for v in times[1:])):
        if causal_index(series,now_s,latency_s=0,max_age_s=max_age_s)!=len(series)-1:
            raise ValueError("Future observation")
    values=dict(rgb=rgb.copy(),q=q.copy(),velocity=(q[-1]-q[-2])/(t[-1]-t[-2]),
                age_s=now_s-np.asarray(times),task_id=task)
    if depth:
        values["depth_m"]=z.copy()
    return values
