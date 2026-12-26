"""Pre-register two diagnostic strata and exclude all previous diagnostic layouts."""
from pathlib import Path
import sys
from unittest.mock import patch
import phase109_glimpsealloc as prior

ROOT = prior.ROOT
OUT = ROOT/'results/phase10-twin-v1'
RANDOM = range(6121000,6121024,2)
POSITIVE = range(6123000,6123600,2)
history = prior.history


def registry():
    yield from history()
    yield prior.OUT/'screen.csv'
    yield prior.OUT/'challenge.csv'
    yield prior.OUT/'glimpsenew/trials.csv'


def design():
    return patch.multiple(prior, OUT=OUT, RANDOM=RANDOM, POSITIVE=POSITIVE, history=lambda: archived)


archived = tuple(registry())
if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args, design():
        prior.assign(args)
