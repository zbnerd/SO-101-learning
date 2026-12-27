"""Frozen 24-scene cohorts, identical to the preceding Guard experiment."""
from phase109_floorbase import fresh
from phase109_span import worker

if __name__=='__main__':
    fresh(worker)
