"""Choose between two already screened re-observation actions. No world state inputs."""
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch
import numpy as np

FIELDS = ('pan','travel','duration','clearance','rim_visible','rim_x','rim_y','rim_span',
          'rim_fraction','block_fraction','block_x','block_y','pan_alignment','arm_shadow')


def features(points, action):
    """Fixed physical units. Zero with zero support denotes no evidence in a height band."""
    angle = action['angle']
    rim = points[(points[:,2] > .043) & (points[:,2] < .055), :2]
    block = points[abs(points[:,2] - .028) < .003, :2]
    def mean(p):
        return p.mean(0) if len(p) else np.zeros(2)
    center = mean(rim)
    target = mean(block)
    arc = np.arctan2(block[:,1], block[:,0] - .0388353) + angle
    return [angle / 1.4, abs(angle) / 1.4, action['seconds'] / 2,
            action['min_mm'] / 100, action['visible'], *list(center / .3),
            np.linalg.norm(np.ptp(rim, axis=0)) / .3 if len(rim) else 0.,
            min(len(rim) / 300, 1.), min(len(block) / 60, 1.), *list(target / .3),
            np.cos(arc).mean() if len(arc) else 0.,
            np.cos(np.arctan2(center[1], center[0] - .0388353) + angle) if len(rim) else 0.]


def ranked(events, default):
    clear = [(e['score'], e['angle'], e) for e in events if e['phase']=='arm_view'
             and e['result']=='clear' and e['score'] is not None]
    clear.sort(key=lambda e:e[:2], reverse=True)
    if len(clear)<2:
        return []
    if clear[0][1]!=default or clear[0][1]==clear[1][1]:
        raise ValueError('inconsistent preview')
    return [x[2] for x in clear[:2]]


@contextmanager
def intervene(policy):
    """Intercept only the first HOME choice, retaining original_turn and its live recheck."""
    from phase09_pitch_ycontrol import Observer
    from phase09_gates_control import view, Stop
    original = Observer.look
    def look(self, owner, angle, packet):
        if self.sim or self.tape.steps or self.looks or getattr(self, 'choice_seen', False):
            return original(self, owner, angle, packet)
        self.choice_seen = True
        offset = len(self.decisions)
        turn = self.original_turn
        def dispatch(agent, selected, observed):
            options = ranked(self.decisions[offset:], selected)
            if options:
                if self.s.latched or self.sim or self.tape.steps or agent is not self:
                    raise Stop('action_stale')
                start = perf_counter()
                cloud,_ = view.points(observed)
                X = np.asarray([features(cloud, v) for v in options], np.float32)
                if X.shape != (2,len(FIELDS)) or not np.isfinite(X).all():
                    raise Stop('action_features')
                pick, probabilities = policy(X)
                if pick not in (0,1):
                    raise Stop('action_invalid')
                cost = 1000*(perf_counter()-start)
                for i,e in enumerate(options):
                    self.record('action_choice', candidate=i, picked=int(i==pick), angle=e['angle'],
                                rule_score=e['score'], p_success=probabilities[i],
                                wall_ms=cost, **dict(zip(FIELDS, X[i].tolist())))
                selected = options[pick]['angle']
            return turn(agent, selected, observed)
        with patch.object(self,'original_turn',dispatch):
            return original(self,owner,angle,packet)
    with patch.object(Observer,'look',look):
        yield
