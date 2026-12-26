"""Run the additional singleton veto on the frozen 24-scene cohort."""
from phase109_floorbase import fresh
from phase109_twinguard import worker

if __name__=='__main__':
    fresh(worker)
