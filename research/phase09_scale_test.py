"""9n. Matched physics test for simulation policies. Frozen evaluation seeds only."""
import sys
from time import sleep

from phase09_compare import expert, parallel, rig, KINDS

FIRST = 2951000
COUNT = 30
SIZES = (50, 100)


def baseline(index):
    sleep(.75*index)
    with rig() as inputs:
        return ([expert(inputs, seed) for seed in range(FIRST+index,FIRST+COUNT,3)],)


if __name__ == "__main__":
    if sys.argv[1:] == ["classic"]:
        parallel(baseline, ("scale_classic",))
    else:
        from phase09_scale_roll import worker
        key, = sys.argv[1:]
        assert key == "check" or key in {f"{k}_{n}" for k in KINDS for n in SIZES}
        parallel(worker, (key+"_trials", key+"_frames"))
