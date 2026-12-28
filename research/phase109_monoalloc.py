"""Disjoint single-block diagnostics. Match the previous 12 sequential and 12 screened cases."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from phase109_crossalloc import OUT as CROSS, ROOT, SPAN, TWIN, prior, archived
from phase109_crossaudit import singles
import phase109_crosspairs as pairs

OUT = ROOT/'results/phase10-mono-v1'
RANDOM = range(6181000,6181024,2)
POSITIVE = range(6183000,6183600,2)
JOBS = ('monoone','monotwo','monothree','monofour')
PAIR = 'monopair'


def design():
    history = (*archived,TWIN/'screen.csv',TWIN/'twinnew/trials.csv',SPAN/'screen.csv',SPAN/'spannew/trials.csv',
               CROSS/'screen.csv',CROSS/'sidenew/trials.csv')
    return patch.multiple(prior,OUT=OUT,RANDOM=RANDOM,POSITIVE=POSITIVE,history=lambda:history)


def grid():
    with patch.object(pairs,'OUT',OUT):
        return list(pairs.design())


def batches():
    cfg = json.loads((OUT/'fixtures.json').read_bytes())
    fresh = [dict(x,id=str(x['seed']),width=30,background='fixed')
             for k in ('random','positive') for x in cfg[k]]
    data = singles()+fresh
    old = [r for file in (SPAN/'hidden.json',CROSS/'more.json') for r in json.loads(file.read_bytes())]
    new = [r for r in grid() if not r['excluded']]
    assert len({x['scene'] for x in data})==len(data)==152
    assert len({x['id'] for x in old+new})==len(old)+len(new)
    for i,job in enumerate(JOBS):
        yield job,dict(policy='Mono',tasks=data[i::4],controls=old[i::4])
    yield PAIR,dict(policy='Cross',tasks=fresh,controls=new)


if __name__=='__main__':
    z,_,_ = prior.init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with prior.local_rig(z,False) as args,design():
        prior.assign(args)
    prior.write(OUT/'grid.csv',grid())
    for k,data in batches():
        print(k,len(data['tasks']),len(data['controls']))
        prior.save(OUT/(k+'.json'),data)
