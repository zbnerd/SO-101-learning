"""Insert the stationary re-observation branch into the default MuJoCo worker."""
from unittest.mock import patch
from phase109_shadeouter import Wide as Shade
import phase109_span as span
from phase109_sim import worker as original
from phase109_shadebase import run


def worker(jobs):
    with patch.object(span,'Span',Shade):
        return original(jobs)


if __name__=='__main__':
    run(worker)
