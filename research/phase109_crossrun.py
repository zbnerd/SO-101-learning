"""Same single-block placements with a fixed 30 mm obstruction in front of the camera."""
from phase109_floorbase import fresh
from phase109_cross import worker

if __name__=='__main__':
    fresh(worker)
