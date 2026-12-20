"""9r-i/l. Causal 30 Hz command shaping. No access to truth or future commands."""
import numpy as np

FPS=30
TOUCH=.15
V,A,J=.334,1.30,22.
TARGET_N=2.7


def limit(x,bound):
    return min(bound,max(-bound,x))


class Jaw:
    def __init__(self,start):
        self.u=[start]*3
        self.filtered=[start]
        self.seen=self.both=False
        self.lock=None

    def change(self,mode,raw,q,reference,samples):
        """samples contains only the two pad sensors since the preceding decision."""
        f=np.asarray(samples).reshape(-1,2)
        self.seen |= bool((f>=TOUCH).any())
        self.both |= bool((f>=TOUCH).all(axis=1).any())
        peak=max(f[-1]) if len(f) else 0.
        prev=self.u[-1]
        target=raw
        if self.seen and mode.startswith("A"):
            if mode in ("A1","A2","A3","A4","A5"):
                ratio=dict(A1=.75,A2=.5,A3=.25,A4=.1,A5=max(.03,1-peak/TARGET_N))[mode]
                target=q+max(raw-q,0)+ratio*min(raw-q,0)
            elif mode=="A6":
                target=max(raw,prev-V/FPS)
            elif mode=="A7" and self.both:
                if self.lock is None:
                    self.lock=q
                target=self.lock
            elif mode=="A8" and self.both:
                target=q-limit(.004*(TARGET_N-peak),.012)
        elif mode.startswith("D"):
            v=prev-self.u[-2]
            a=v-self.u[-2]+self.u[-3]
            if mode=="D1":
                target=prev+limit(raw-prev,V/FPS)
            elif mode=="D2":
                target=prev+v+limit(raw-prev-v,A/FPS**2)
            elif mode=="D3":
                target=prev+v+a+limit(raw-prev-v-a,J/FPS**3)
            elif mode=="D4":
                # Derivatives of a velocity-limited ramp averaged over 16 and 6 frames.
                last=self.filtered[-1]
                self.filtered.append(last+limit(raw-last,V/FPS))
                kernel=np.convolve(np.ones(16),np.ones(6))/96
                target=np.dot(kernel,([self.filtered[0]]*21+self.filtered)[-21:])
                assert abs(target-prev)<=V/FPS+1e-9 and abs(target-prev-v)<=A/FPS**2+1e-9
                assert abs(target-prev-v-a)<=J/FPS**3+1e-9
            elif mode=="D5":
                self.filtered.append(raw)
                target=np.mean(([self.filtered[0]]*4+self.filtered)[-5:])
            elif mode=="D6":
                target=.8*prev+.2*raw
            elif mode=="D7":
                t=1/5
                target=prev+(raw-prev)*t**3*(10-15*t+6*t*t)
            elif mode=="D8":
                target=q+limit(raw-q,.012)
            elif mode=="D9" and self.seen:
                # Force feedback only when at least one pad has registered contact.
                target=q+limit(.004*(peak-TARGET_N),.012)
            elif mode=="D10":
                target=reference+.0006*np.tanh((raw-reference)/.01)
        assert np.isfinite([raw,target]).all()
        self.u.append(target)
        return float(target)


def blend(mode,proposals,prev):
    """Oldest to newest absolute predictions for the same physical time."""
    age=np.arange(len(proposals)-1,-1,-1)
    weight={"C4":np.ones_like(age),"C5":np.exp(-.5*age),
            "C6":len(age)-age,"C7":1/(.001+abs(np.asarray(proposals)[:,5]-prev))}[mode]
    return np.average(proposals,axis=0,weights=weight)


def statistics(samples):
    if not samples:
        return {}
    x=np.asarray(samples)
    force=x[:,1:3]
    def first(mask):
        ix=np.flatnonzero(mask)
        return int(ix[0]) if len(ix) else None
    one=first(force.max(1)>=TOUCH)
    both=first(force.min(1)>=TOUCH)
    overload=first((force.max(1)>12)|(x[:,3]>3))
    def step(i):
        return int(x[i,0]) if i is not None else None
    def delay(i):
        if i is not None and overload is not None:
            return (overload-i)*1000/600
    return dict(first_touch=step(one),first_pair=step(both),overload_step=step(overload),
                one_ms=delay(one),both_ms=delay(both),closure_n=force.mean(),
                closure_peak=force.max(),imbalance_n=abs(force[:,0]-force[:,1]).mean(),
                additional_rad=x[one,4]-x[one:,4].min() if one is not None else None)
