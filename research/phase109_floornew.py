"""New paired scenes, same placements and observations as floorbase."""
from phase109_floorold import worker
from phase109_floorbase import fresh

if __name__=='__main__':
    fresh(worker)
