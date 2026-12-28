"""Locked mixed-shape evaluation. Interpolate only within the same side of HOME."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from hashlib import sha256
import json,sys,multiprocessing as mp
from pathlib import Path
from unittest.mock import patch
import numpy as np

import phase110_explore as experiment
from phase110_explore import ROOT, OUT, digest, read, fixed, rollout, initialize, lock
from phase110_action import intervene
from phase110_labels import fixture, check_pair
from phase110_value import Predictor


def endpoint(angles, probs):
    a,b=angles
    if not np.isfinite([a,b,*probs]).all() or min(probs)<0 or max(probs)>1:
        raise ValueError('invalid proposal')
    if a*b<=0 or sum(probs)==0:
        w=float(probs[1]>probs[0])
    else:
        w=probs[1]/sum(probs)
    return (1-w)*a+w*b,w


@contextmanager
def generate(policy):
    # This wrapper is installed before the existing dispatch. turn() always
    # recomputes the actual 600 Hz preview on the NEW path before authorization.
    from phase09_pitch_ycontrol import Observer
    from phase09_gates_control import motion
    with intervene(policy):
        choose=Observer.look
        def look(self,owner,angle,packet):
            if self.looks or self.sim or self.tape.steps or getattr(self,'choice_seen',False):
                return choose(self,owner,angle,packet)
            beginning=len(self.audit)
            original=self.original_turn
            def launch(agent,selected,observed):
                scores=[v for v in self.audit[beginning:] if v['kind']=='action_choice']
                if scores:
                    assert len(scores)==2 and sum(v['picked'] for v in scores)==1
                    angles=[v['angle'] for v in scores]
                    prob=[v['p_success'] for v in scores]
                    selected,w=endpoint(angles,prob)
                    state=motion.fb.Robot.read(self.t)
                    u=motion.yaw_path(state,selected)
                    assert abs(u[-1,0]-selected)<1e-8
                    self.record('generated_path', angle=selected,blend=w,
                                distinct=int(min(abs(selected-q) for q in angles)>1e-7),
                                path_frames=len(u),path_sha=sha256(u.astype('<f8').tobytes()).hexdigest())
                return original(agent,selected,observed)
            with patch.object(self,'original_turn',launch):
                return choose(self,owner,angle,packet)
        with patch.object(Observer,'look',look):
            yield


def one(root,f,kind):
    if kind=='legacy':
        rollout(root,f,'legacy',None)
        return
    events=rollout(root,f,'rule',fixed(0))
    base=[v for v in events if v['kind']=='action_choice']
    if base:
        # No outcome is consulted by the predictor. Execute the generated path live.
        with patch.object(experiment,'intervene',generate):
            alt=rollout(root,f,'generated',Predictor(root))
        check_pair(base,[e for e in alt if e['kind']=='action_choice'])
        alt=rollout(root,f,'alternate',fixed(1))
        check_pair(base,[e for e in alt if e['kind']=='action_choice'])


def evaluate(p):
    cfg=json.loads((OUT/'freeze.json').read_text())
    assert digest(OUT/'lock.json')==cfg['base']
    assert json.loads((OUT/'lock.json').read_text())==json.loads(json.dumps(lock()))
    assert all(digest(ROOT/'research'/f'phase110_{key}.py')==h for key,h in cfg['sources'].items())
    assert all(digest(OUT/(s+'_choices.csv'))==h for s,h in cfg['labels'].items())
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn'),
                             initializer=initialize,initargs=(p,'test')) as pool:
        jobs=[pool.submit(one,p,f,arm) for f in fixture('test') for arm in ('mixed','legacy')]
        for job in as_completed(jobs):
            job.result()


if __name__=='__main__':
    evaluate(Path(sys.argv[1]).resolve())
