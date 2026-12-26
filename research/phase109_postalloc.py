"""Freeze round-bin pilot fixtures before controller execution. Never read protected trials."""
from pathlib import Path
from unittest.mock import patch
import json

from phase09_payload_protocol import old, fingerprint


def fixtures():
    # A geometry stratum for shoulder proximity, not selected on IK, perception or outcomes.
    for j, group in enumerate(('narrow','bin','both'), 1):
        start = 5940000+1000*j
        count = 0
        for seed in range(start,start+1000,2):
            with patch.dict(old.START,{group:seed}):
                s = old.layout(group,seed)
            x,y,_ = s.dest
            if group=='bin' and not (.198<=x<=.225 and -.087<=y<=-.040):
                continue
            yield dict(seed=seed,group=group,scene=fingerprint(s),split='posture_pilot')
            count += 1
            if count==4:
                break
        assert count==4


def protocol():
    return dict(pilot=list(fixtures()), blocked=[4851002,4851022],
                profiles={'normal':None,'raised':[20,.26],'high':[40,.46]},
                factorial=['-'.join((axis,jaw,profile)) for axis in ('x','y')
                           for jaw in ('stock','reverse') for profile in ('normal','raised','high')],
                paired=['all-stock-normal','x-stock-raised','y-stock-raised'],
                score='strict_complete + verified + home + last 60 seated + last 15 HOME, <=18000 ticks',
                adoption='recover at least one blocked, retain five, no pilot losses or safety events',
                controls='no motion after an unverified plan; no change to safety margins, fallback or horizon')


if __name__=='__main__':
    root = Path(__file__).resolve().parents[1]/'results/phase10-posture-v1'
    root.mkdir(exist_ok=True)
    (root/'protocol.json').write_text(json.dumps(protocol(),indent=2)+'\n')
