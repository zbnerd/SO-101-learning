"""Frozen Guard on the same 24 new diagnostic scenes as the early-veto policy."""
from phase109_floorbase import fresh
from phase109_twinguard import worker

if __name__=='__main__':
    fresh(worker)
