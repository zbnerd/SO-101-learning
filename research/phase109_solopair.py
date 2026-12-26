"""Single-camera replay on frozen inputs. No parameter fitting."""
from phase109_soloold import worker
from phase109_viewbase import fresh

if __name__=='__main__':
    fresh(worker)
