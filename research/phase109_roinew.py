"""Closed-loop pixel-aligned ROI veto on the frozen new scenes."""
from unittest.mock import patch
from phase109_preold import Precheck,first
from phase109_floorbase import fresh
from phase109_roi import attach


class Region(Precheck):
    def hooks(self,stack):
        super().hooks(stack)
        attach(self,stack)


def worker(jobs):
    with patch.object(first.post,'Posture',Region):
        return first.original(jobs)


if __name__=='__main__':
    fresh(worker)
