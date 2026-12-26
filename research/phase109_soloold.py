"""Add one fixed depth view only to a failed hole-only retry, previous 19 scenes."""
from unittest.mock import patch
from phase109_solo import attach
from phase109_viewpair import Joint,first


class Solo(Joint):
    def hooks(self,stack):
        super().hooks(stack)
        attach(self,stack)


def worker(jobs):
    with patch.object(first.post,'Posture',Solo):
        return first.original(jobs)


if __name__=='__main__':
    with patch.object(first.post,'worker',worker):
        first.pilot.main(0)
