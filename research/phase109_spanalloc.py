"""Freeze 12 unfiltered and 12 sensor-screened new single-block diagnostic placements."""
from pathlib import Path
import sys
from unittest.mock import patch
from phase109_twinalloc import ROOT,OUT as TWIN,prior,archived

OUT = ROOT/'results/phase10-span-v1'
RANDOM = range(6141000,6141024,2)
POSITIVE = range(6143000,6143600,2)


def design():
    paths = (*archived,TWIN/'screen.csv',TWIN/'twinnew/trials.csv')
    return patch.multiple(prior,OUT=OUT,RANDOM=RANDOM,POSITIVE=POSITIVE,history=lambda:paths)


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args, design():
        prior.assign(args)
