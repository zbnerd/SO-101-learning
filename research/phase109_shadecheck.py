"""Repeat the identical pre-grasp boundary test with a same-side second witness."""
from phase109_shadepair import Pair
import phase109_shadeguard as gate


base=gate.check

def check(jobs):
    gate.Shade=Pair
    return base(jobs)


if __name__=='__main__':
    import phase109_shadecheck as entry
    gate.check=entry.check
    gate.run()
