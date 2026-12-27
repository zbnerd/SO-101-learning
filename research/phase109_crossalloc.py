"""Disjoint diagnostic cohorts, with the same sensor screening as the preceding experiments."""
from pathlib import Path
import sys
from unittest.mock import patch
from phase109_spanalloc import OUT as SPAN, prior, ROOT, TWIN, archived

OUT = ROOT/'results/phase10-cross-v1'
RANDOM = range(6161000,6161024,2)
POSITIVE = range(6163000,6163600,2)


def design():
    history = (*archived,TWIN/'screen.csv',TWIN/'twinnew/trials.csv',SPAN/'screen.csv',SPAN/'spannew/trials.csv')
    return patch.multiple(prior,OUT=OUT,RANDOM=RANDOM,POSITIVE=POSITIVE,history=lambda:history)


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args,design():
        prior.assign(args)
