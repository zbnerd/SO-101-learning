"""Physical line-of-sight fixture in the renderer, outside the table. Never edit a depth pixel."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def screen(t,width,reference):
    configure = t.configure
    tables = [t,t.background]
    initial = [(x.m.geom('shade').pos.copy(),x.m.geom('shade').size.copy()) for x in tables]

    def place(*args,**kwargs):
        value = configure(*args,**kwargs)
        for table in (tables if reference else [t]):
            if width:
                g = table.m.geom('shade')
                g.pos[:] = [.620,0.,.314]
                g.size[:] = [.001,width/2000.,.020]
                table.mj.mj_forward(table.m,table.d)
        return value

    try:
        with patch.object(t,'configure',place):
            yield
    finally:
        for table,(pos,size) in zip(tables,initial):
            table.m.geom('shade').pos[:] = pos
            table.m.geom('shade').size[:] = size
            table.mj.mj_forward(table.m,table.d)
