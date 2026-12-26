"""Paired regression only. Original C, carry/placement shell, return shell/search, both."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import multiprocessing as mp
import platform

import numpy as np
import scipy
import torch

import phase09_pitch_roll as old
import phase09_fsm_home as home
import phase09_gates_chain as chain
import phase09_pitch_xcontrol as fusion
from phase09_expert_pack import pack, unpack
from phase10_zone_control import Guided
from phase109_shell import RoundEnvelope, ShortReturn
from phase109_evidence import OUT, read, save, mounts, proof, table


ARMS = ('both', 'carry', 'home', 'base')


def run(args, item, arm, reference):
    t = args[0]
    seed = int(item['seed'])
    db = old.ledger.episode('recovery109', seed, item['scene'], item['split'], arm)
    db.meta['source'] = {f.name:old.ledger.filehash(f) for f in Path.cwd().glob('phase*.py')}
    agent = Guided(*args, seed)
    agent.configure('C')
    agent.tape = tape = old.ledger.Capture(t, agent, db)
    tic = perf_counter()
    with old.record_routes(db), old.solvers(db), tape.observe(), ExitStack() as stack:
        if arm in ('carry', 'both'):
            stack.enter_context(patch.object(fusion, 'Envelope', RoundEnvelope))
        if arm in ('home', 'both'):
            stack.enter_context(patch.object(chain, 'Return', ShortReturn))
            stack.enter_context(patch.object(home, 'Return', ShortReturn))
        agent.hooks(stack)
        row, ev = old.measure(agent, old.layout(item), item['group'], arm)
    elapsed = perf_counter()-tic
    # No feedback from original blocks, live scene labels, score or restore state.
    assert row['initial'] == reference['initial'] and item['scene'] == reference['scene']
    assert row['steps'] <= 18000 and row['frames'] == len(tape.audit.rows)
    key = dict(original=reference['track'], arm=arm)
    options = []
    for i, c in enumerate(agent.choices):
        for o in c.get('place_options') or [{}]:
            opt = o.get('path', {})
            options.append(dict(**key, choice=i, rank=c['rank'], reason=c['reason'],
                selected=c['selected'], offset_mm=round(1000*o['offset']) if o else '',
                lower=o.get('lower'), **{k:c.get(k) for k in ('T1','T2','T3','T4','T5')},
                **{k:opt.get(k) for k in ('planned','status','clear_mm','start_mm','radius_mm')}))
    home_log = [dict(**key, **info) for info in agent.plan_rows]
    live = [x for x in agent.checklog if x['stage']=='carry' and not x['forecast']]
    last = live[-1] if live else {}
    audit = tape.audit.rows
    seated = len(audit)>=60 and all(x['seated'] for x in audit[-60:])
    returned = len(audit)>=15 and all(x['home'] for x in audit[-15:])
    prehome = next((i for i,k in enumerate(tape.states) if k=='RETURN_HOME'), len(audit))
    before = prehome>=60 and all(x['seated'] for x in audit[prehome-60:prehome])
    verdict = int(seated and returned and row['home'] and row['verified'] and row['strict_complete'])
    row.update(**key, scene=item['scene'], split=item['split'], wall_s=elapsed, planning_s=agent.planning,
               veto=agent.s.latched, peak_load_n=max(tape.phys['load'],default=0.),
               n_choices=len(agent.choices), n_T2=sum(x['T2'] for x in agent.choices),
               n_T4=sum(x['T4'] for x in agent.choices), sim_s=row['steps']/600,
               seated60=int(seated), seated_before_home=int(before), home15=int(returned),
               recovered=verdict, prehome_frame=prehome, live_checks=last.get('checks600'),
               live_mm=1000*last['min600'] if 'min600' in last else None,
               approach_s=max((x['wall_s'] for x in ev if x.get('previous')=='PLAN_APPROACH'),default=None),
               look_sha=sha256(np.asarray(tape.actions[:940]).tobytes()).hexdigest(),
               **{k:agent.rec.get(k) for k in ('home_time','rest_error','rest_speed','plan_clear_mm',
                                           'arr_coverage','arr_delta_mm','plan_start_mm','plan_radius_mm',
                                           'coverage','uncertainty','ox','oy','height','hidden')})
    print('RESULT',key,row['reason'],verdict, 'votes',row['n_T2'],row['n_T4'],
          [(x['reason'],x['status'],x['clear_mm']) for x in options[:2]], flush=True)
    db.event('evaluation', channel='labels', recovered=verdict, seated60=seated)
    manifest = tape.export(row, ev, native_only=True)
    dst = OUT/'blocks'/db.dst.name
    size = pack(db.dst, dst)
    h = old.ledger.filehash
    receipt = dict(**key, size=size, path=str(dst.relative_to(OUT)), index=h(dst/'index.json'),
                   payload=h(dst/'payload.zst'), manifest=h(db.dst/'manifest.json'),
                   samples=manifest['physics'], exact=manifest['exact'], comparisons=manifest['comparisons'])
    assert sha256(dict(unpack(dst))['manifest.json']).hexdigest()==receipt['manifest']
    return dict(trials=[row], options=options, returns=home_log, receipts=[receipt],
                stages=[dict(**key, **e) for e in ev])


def worker(jobs):
    torch.set_num_threads(1)
    old.ledger.ROOT = Path('/kaggle/temp/recovery109')
    with old.rig() as args:
        assert args[0].mj.__version__=='3.3.7'
        return [run(args, *job) for job in jobs]


if __name__=='__main__':
    torch.set_num_threads(1)
    pins, roots = mounts()
    proof(pins, roots['zo-proof'])
    refs = {r['track']:r for r in read(roots['zo-proof']/'trials.csv') if r['track'] in pins['tracks']}
    items = {str(x['seed']):x for x in json.loads(Path('proof_alloc.json').read_bytes())['jobs']['zo-proof']}
    assert len(refs)==7 and all(r['reason']=='approach_tamp_unverified' for r in refs.values())
    jobs = [(items[r['seed']], arm, r) for arm in ARMS for r in refs.values()]
    save('setup.json', dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
          torch=str(torch.__version__), mujoco='3.3.7', hz=30, substeps=20, horizon=900, arms=ARMS,
          source={f.name:old.ledger.filehash(f) for f in Path.cwd().glob('phase*.py')}))
    with mp.get_context('spawn').Pool(3) as pool:
        records = sum(pool.map(worker, [jobs[i::3] for i in range(3)]), [])
    assert len(records)==28
    for key in records[0]:
        table(key+'.csv', [x for result in records for x in result[key]])
