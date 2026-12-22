"""New graph and observation dataset. Fixed views are trials without dispatch."""
import copy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from phase10_zone_roll import worker,parallel,h,ledger,wire,filehash,JOB
import phase10_zone_graph as graph
from phase10_zone_views import inspect, OFFSETS


def extra(args,seed,initial,arrays):
    t,r,p,model=args
    cloud=[arrays[f'cloud{i}'] for i in range(3)]
    cameras=[arrays[f'cal{i}'] for i in range(3)]
    nodes=graph.graph(graph.links_from_robot(t),arrays['robot'],cloud,cameras,
                      float(np.mean(arrays['voxel']==-1)))
    arrays['nodes']=nodes
    arrays['edges']=graph.edges(nodes)
    for name in tuple(arrays):
        if name.startswith('plan_'):
            arrays['tcp_'+name[5:]]=graph.candidate(p.empty,arrays[name][-1])
    rows=[]
    for index in range(len(OFFSETS)):
        with patch.object(t,'d',copy.copy(t.d)):
            rows.append(inspect(t,r,model,seed,index,initial,arrays))
    return rows


def collect(index):
    return worker(index,extra)


if __name__=='__main__':
    start=perf_counter()
    path=h.OUT/'runtime.json'
    meta=dict(job=JOB,config=ledger.CONFIG,spec=filehash(Path('allocation.json')),
              hz=[600,30],minimum_mm=8,complete=False,offsets=OFFSETS)
    path.write_bytes(wire(meta))
    parallel(collect,('scenes','choices','maps','stations'))
    path.write_bytes(wire(dict(meta,wall=perf_counter()-start,complete=True)))
