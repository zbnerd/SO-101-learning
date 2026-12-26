"""First accepted round-bin reading. Veto only, never authorize a motion."""
import numpy as np

PIVOT_MM = 38.8353
HOME_TOL = .01
CORNER_MM = np.hypot(50.,20.)


def gap_mm(center,pan,required_mm):
    """Signed planar clearance of the calibrated shoulder box, vertical overlap required."""
    x,y = np.asarray(center)*1000-[PIVOT_MM,0.]
    c,s = np.cos(pan),np.sin(pan)
    u,v = c*x-s*y,s*x+c*y
    return np.hypot(u-np.clip(u,0.,50.),np.maximum(0.,np.abs(v)-20.))-required_mm


def evaluate(center,pan,radius_mm,pad_mm):
    need = radius_mm+pad_mm
    angles = np.linspace(-HOME_TOL,HOME_TOL,201)
    curve = gap_mm(center,angles,need)
    # The nearest angular sample is <= half a step away. The radius bounds box motion.
    upper = float(curve.max()+CORNER_MM*HOME_TOL/(len(angles)-1)+1e-9)
    return dict(zero_mm=float(curve[100]),current_mm=float(gap_mm(center,pan,need)),
                home_upper_mm=upper,required_mm=need,pan_start=pan,radius_mm=radius_mm,
                pad_mm=pad_mm,center_x=center[0],center_y=center[1])


def check(b,pan):
    from phase109_shell import certified,shape
    from phase09_carry_plan import MARGIN
    if b is None or not certified(b) or not np.isfinite(pan):
        return dict(status='unknown')
    radius,height = shape(b)
    if height<=.0244:
        return dict(status='unknown')
    record = evaluate(b.center,pan,radius*1000,(MARGIN+b.uncertainty+.002)*1000)
    status = ('placement_infeasible' if record['home_upper_mm']<=0 else
              'start_blocked' if record['current_mm']<=0 else 'continue_checks')
    return dict(record,status=status,measured_r_mm=500*max(b.outer),
                sigma_mm=b.uncertainty*1000,coverage=b.coverage)
