"""Pre-descent veto on the original 19 cases."""
from unittest.mock import patch
from phase109_precheck import attach
from phase109_viewpair import Joint,first


class Precheck(Joint):
    def hooks(self,stack):
        super().hooks(stack)
        attach(self,stack)


def worker(jobs):
    with patch.object(first.post,'Posture',Precheck):
        return first.original(jobs)


if __name__=='__main__':
    with patch.object(first.post,'worker',worker):
        first.pilot.main(0)
