"""Repeat the identical pre-grasp boundary test after extending the camera baseline."""
from phase109_shadeouter import Wide
import phase109_shadeguard as gate


base=gate.check

def check(jobs):
    gate.Shade=Wide
    return base(jobs)


if __name__=='__main__':
    import phase109_shadewide as entry
    gate.check=entry.check
    gate.run()
