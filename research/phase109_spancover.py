"""Retest all eight earlier occlusion cases, including the five prior failures."""
from phase109_glimpsegroup import run
from phase109_span import worker

if __name__=='__main__':
    run(worker)
