"""Closed-loop high resolution veto on the frozen new scenes."""
from unittest.mock import patch
from phase109_preold import Precheck,first
from phase109_floorbase import fresh
from phase109_rayguard import attach


class Fine(Precheck):
    def hooks(self,stack):
        super().hooks(stack)
        attach(self,stack)


def worker(jobs):
    with patch.object(first.post,'Posture',Fine):
        return first.original(jobs)


if __name__=='__main__':
    fresh(worker)
