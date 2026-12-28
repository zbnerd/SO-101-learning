"""If a single station was clear, seek the second witness on its side of the wrist."""
from unittest.mock import patch
from phase109_shadeouter import inner,INNER,OUTER,station,calibrated

NEIGHBORS=((.06,0.),(-.06,0.),(0.,.06),(0.,-.06))


class Pair(inner.Shade):
    def positions(self):
        yield from INNER+OUTER
        # Only previous sensor statuses, never labels or target coordinates, select this quartet.
        visible=[a for a in self.audit if a['kind']=='shade_view' and a['status']=='visible']
        if len(visible)==1:
            p=visible[0]
            for dx,dy in NEIGHBORS:
                yield (p['x']+dx,p['y']+dy)

    def confirm_views(self,*args):
        with patch.multiple(inner,station=station,calibrated=calibrated,STATIONS=self.positions()):
            return super().confirm_views(*args)
