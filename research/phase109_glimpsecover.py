"""Reobservation with native review on the same additional sensor-screened stratum."""
from phase109_glimpsegroup import run
from phase109_glimpsereview import worker

if __name__=='__main__':
    run(worker)
