"""Reproduce the supplied 10b notebook without mounting the old Test set."""
import ast
import base64
import csv
import io
import json
from pathlib import Path
import sys
import zlib
from phase10_rpl_draft import create, R, load, save, digest

OLD = R.parent/'results/phase10-observation-v1'
OUT = R.parent/'results/phase10-affordance-v1'


def pilot(work, original):
    if digest(original)!="87cc583cbb8b43e0e7280f77783a9717ee26bbee5ef3ad51056f363144fdbb58":
        raise ValueError("Unexpected pilot notebook")
    book = load(original)
    cells = [''.join(c['source']) for c in book['cells']]
    archive = ast.literal_eval(ast.parse(cells[2]).body[0].value)
    embedded = list(csv.DictReader(io.StringIO(zlib.decompress(base64.b64decode(archive)).decode())))
    with (OLD/'options.csv').open() as f:
        rows = list(csv.DictReader(f))
    fixed = [r for r in rows if r['split'] in ('train','valid') and r['action'] in '0345']
    assert len(rows)==788 and len(fixed)==416 and embedded==fixed
    with (OLD/'decisions.csv').open() as f:
        ppo = [dict(seed=int(r['seed']),action=int(r['action']),hit=int(r['success']))
               for r in csv.DictReader(f) if (r['split'],r['arm'],r['model_seed'])==('valid','sparse','43')]
    conf = dict(template=digest(original), options=digest(OLD/'options.csv'),requests=[0,3,4,5],ppo=ppo)
    folder = work/'aff-pilot'
    create(folder,'aff-pilot',conf,['phase10_aff_metrics','phase10_aff_pilot'],[])
    target = next(folder.glob('*.ipynb'))
    nb = load(target)
    nb['cells'][0]['source']='# Phase 10.5 · 10b 고정 관측 416건과 행동별 확률 검증'
    nb['cells'].pop()
    for c in book['cells']:
        if c['cell_type']=='code':
            c.update(execution_count=None,outputs=[])
            compile(''.join(c['source']),'input','exec')
        nb['cells'].append(c)
    nb['cells'].append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],
        source='from phase10_aff_pilot import audit\naudit(records,predictions,directory,NAMES,config)'))
    save(target,nb)


if __name__=='__main__':
    pilot(Path(sys.argv[1]),Path(sys.argv[2]))
