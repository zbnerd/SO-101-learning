"""Original Reviewed, with its calibrated fallback active in all 24 fresh scenes."""
from phase109_floorbase import fresh
from phase109_glimpsereview import worker

if __name__=='__main__':
    fresh(worker)
