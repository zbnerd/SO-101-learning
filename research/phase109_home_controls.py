"""Isolated HOME regression. Use the original fixed socket only, no new perception model."""
from pathlib import Path
from unittest.mock import patch
import csv
import numpy as np
from phase109_collect import ROOT, init, local_rig


def run(args):
    import phase109_paths as path
    import phase09_fsm_home as home
    from phase109_shell import ShortReturn
    print(ShortReturn.__mro__, flush=True)
    a, res = path.prefix(args, 5911000)
    model = path.template(args[0].mj)
    propose, finish = path.propose, path.finish
    rows = []
    for case, name in [('clear','direct'), ('inner','right'), ('sealed','direct')]:
        seed = 5911100+list(path.CASES).index(case)
        for planner in (home.Return, ShortReturn):
            row = dict(case=case, name=name, seed=seed, planner=planner.__name__)
            def selection(*args):
                options, approved = propose(*args)
                info = next(r for r in options if r['name']==name)
                row.update(allowed=len(approved), reason=info['reason'], valid=info['valid'])
                return [info], {k:v for k,v in approved.items() if k==name}

            def observe(b, pl, u, props):
                result = finish(b, pl, u, props)
                end = b.tape.audit.rows[-60:]
                row.update(result, seated60=int(len(end)==60 and all(x['seated'] for x in end)))
                for i, item in enumerate(b.plan_rows):
                    for key in ('method','status','start_mm','end_mm','clearance_mm','seconds','direct'):
                        row[f'home{i}_{key}'] = item.get(key)
                return result

            with patch.object(path, 'propose', selection), patch.object(path, 'finish', observe), \
                    patch.object(home, 'Return', planner):
                path.scene(a, res, model, case, seed, [])
            print(row, flush=True)
            rows.append(row)
    return rows


if __name__=='__main__':
    z, _, _ = init(ROOT/'results/local/recovery-controls', ROOT/'.venv/so101-assets')
    with local_rig(z,False) as args:
        result = run(args)
    out = ROOT/'results/phase10-recovery-v1'
    out.mkdir(exist_ok=True)
    with (out/'controls.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in result for k in r)))
        writer.writeheader()
        writer.writerows(result)
