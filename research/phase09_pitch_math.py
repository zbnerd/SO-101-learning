"""Pure proposal geometry and normalized costs. No state labels or simulator access."""
import numpy as np


def angle(q):
    return np.pi/2 - sum(q[1:4])


def interval(lo,hi,q,origin,clearance,span):
    # One-sided pitch toward the bent-elbow solution. No joint beyond the TRF interior.
    # Bound the swept tip by the available vertical distance, and the wrist by its free arc.
    spare=angle(lo+.001)-origin
    wrist=q[3]-lo[3]-.001
    return max(0.,min(spare,wrist,np.arctan2(max(0.,clearance),span)))


def candidates(cap,xy,width,yaw,base,uncertainty,reference):
    radius=np.linalg.norm(xy)
    azimuth=np.arctan2(xy[1],xy[0])
    # Local angular scale for one half-width of alignment error, enlarged for off-axis poses.
    scale=np.arctan2(width/2+uncertainty,max(radius,1e-6))
    adaptive=scale*(1+abs(np.sin(yaw-azimuth))+abs(np.sin(azimuth+base)))
    return {"uniform":np.linspace(0,cap,7)[1:], "coarse":np.linspace(0,cap,4)[1:],
            "adaptive":np.minimum(cap,[adaptive,1.5*adaptive,2*adaptive,reference])}


def profile(f,mode):
    if mode=="quintic":
        return f**3*(10.-15.*f+6.*f*f)
    return f


def components(pose,limit,conditioning,gap,travel,speed,duration,stability):
    # All entries are non-negative penalties, only evaluated after hard constraints.
    return dict(residual=pose,limit=1/(1+max(limit,0)/.10),singular=1/(1+conditioning/.01),
                clearance=1/(1+max(0,gap)/.012),travel=travel/(2*np.pi),
                dynamics=speed,duration=duration/30,contact=stability)


def cost(values):
    return float(np.dot([values[k] for k in ("residual","limit","singular","clearance",
                        "travel","dynamics","duration","contact")],[.1,.15,.1,.15,.1,.1,.1,.2]))
