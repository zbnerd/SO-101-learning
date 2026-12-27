"""Independently reconcile paired trials, receipts, original offset failures, inputs and CPU builds."""
import base64
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import csv
import json
import platform
import re
import shutil
import sys

from phase109_book import ROOT, PREV, bundle, digest, source_path
from phase109_collect import OUT as PRIOR

OUT = ROOT/'results/phase10-recovery-v1'
TRACKS = json.loads((PRIOR/'old/audit.json').read_bytes())['transport']['tracks']
ARMS = ('base','home','carry','both','via','focus','settle')
JOBS = {'recovery':1, 'via':1, 'focus':1, 'settle':1}
METRICS = ['mounts.json','proof.json','offsets.csv','setup.json','trials.csv','options.csv',
           'stages.csv','receipts.csv','returns.csv']


def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(p, data):
    with p.open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def save(p, data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def import_run(scratch, job, number):
    sent, pull = scratch/job, scratch/('pull-'+job)
    download = scratch/f'{job}-v{number}'
    metadata = json.loads((sent/'kernel-metadata.json').read_bytes())
    actual = json.loads((pull/'kernel-metadata.json').read_bytes())
    for k in ('id','is_private','enable_gpu','enable_tpu','enable_internet','docker_image'):
        assert metadata[k]==actual[k],k
    assert actual['is_private'] and not any(actual[k] for k in ('enable_gpu','enable_tpu','enable_internet'))
    assert sorted(actual['kernel_sources'])==sorted(k.rsplit('/',1)[0] for k in metadata['kernel_sources'])
    assert 'KernelWorkerStatus.COMPLETE' in (download/'status').read_text()
    def code(root):
        book = json.loads((root/metadata['code_file']).read_bytes())
        return [''.join(c['source']).strip() for c in book['cells'] if c['cell_type']=='code']
    assert code(sent)==code(pull)
    raw = base64.b64decode(re.search(r"b64decode\('([^']+)'\)",code(pull)[0])[1])
    assert raw==bundle(job)
    setup = json.loads((download/'setup.json').read_bytes())
    for name,h in setup['source'].items():
        assert digest(source_path(job,name))==h,name
    for name in ('proof.json','mounts.json','offsets.csv'):
        assert digest(download/name)==digest(PRIOR/'kaggle'/name),name
    sources = json.loads((download/'mounts.json').read_bytes())['sources']
    assert metadata['kernel_sources']==[f'geekdele/so101-{k}/{v}' for k,v in sources.items()]
    dest = OUT/job
    dest.mkdir(exist_ok=True,parents=True)
    metrics = {}
    for name in METRICS + ([] if job=='recovery' else ['sensing.csv']):
        assert name in (download/'files').read_text()
        shutil.copyfile(download/name,dest/name)
        metrics[name] = digest(dest/name)
    return dict(id=metadata['id'],version=number,status='COMPLETE',private=True,internet=False,
                device='CPU',docker=metadata['docker_image'],inputs=metadata['kernel_sources'],
                bundle=sha256(raw).hexdigest(),metrics=metrics)


def load():
    ref = {r['track']:r for r in read(PREV/'zo-proof/trials.csv') if r['track'] in TRACKS}
    rows, forecasts, homes = {}, {}, {}
    for job in JOBS:
        folder = OUT/job
        data = read(folder/'trials.csv')
        receipts = read(folder/'receipts.csv')
        options = read(folder/'options.csv')
        returns = read(folder/'returns.csv')
        stages = read(folder/'stages.csv')
        assert len(receipts)==len(data)==(28 if job=='recovery' else 7)
        for r in data:
            tr = r['original']
            label = r['arm'] if job=='recovery' else job
            k = (tr,label)
            assert k not in rows and tr in TRACKS
            def select(source):
                return [x for x in source if (x['original'],x['arm'])==(tr,r['arm'])]
            rows[k] = r
            forecasts[k] = select(options)
            homes[k] = select(returns)
            rec, = select(receipts)
            assert rec['samples']==r['steps'] and rec['exact']==rec['comparisons']
            assert all(ref[tr][j]==r[j] for j in ['initial','scene','seed','split'])
            assert 940<=int(r['steps'])<=18000 and int(r['frames'])==int(r['steps'])//20
            assert '|'.join(x['state'] for x in select(stages))==r['states']
            assert len({x['choice'] for x in forecasts[k]})==int(r['n_choices'])
            assert int(r['recovered'])==int(all(r[j]=='1' for j in
                ('hold','placed','seated60','verified','home15','home','strict','complete')))
            if int(r['recovered']):
                assert r['stop']=='COMPLETE' and not r['veto']
                assert float(r['rest_error'])<=.01 and float(r['rest_speed'])<=.02
                assert float(r['peak_pad_n'])<=12 and float(r['peak_load_n'])<=3
                assert not any(int(r[x]) for x in ('collision','unexpected','drop'))
                assert float(r['live_mm'])>0 and int(r['live_checks'])>0
                assert any(x['status']=='clear' and float(x['clearance_mm'])>0 for x in homes[k])
    for track in TRACKS:
        assert len({rows[track,x]['look_sha'] for x in ARMS})==1
        for arm in ('base','home'):
            assert all(rows[track,arm][j]==ref[track][j] for j in ('reason','stop','steps','failure'))
    originals = read(PRIOR/'kaggle/offsets.csv')
    for arm in ('base','home'):
        for track in TRACKS:
            a = forecasts[track,arm]
            b = [o for o in originals if o['track']==track]
            assert len(a)==len(b)
            for x,y in zip(a,b):
                assert x['offset_mm']==y['offset_mm'] and x['status']==y['status']
                assert abs(float(x['clear_mm'])-float(y['clear_mm']))<1e-7
    return rows, forecasts, homes


def compare_returns(rows, homes):
    side = []
    for t in TRACKS:
        variants = ('via','focus','settle')
        key = [rows[t,k] for k in variants]
        comparison = dict(track=t)
        for name in ('preclose','prehome_frame','hold','transfer','seated_before_home','verified'):
            assert len({r[name] for r in key})==1,(t,name)
        comparison.update(prehome=int(key[0]['prehome_frame']) if key[0]['verified']=='1' else '')
        for arm,r in zip(variants,key):
            h = next((x for x in homes[t,arm] if x['status']=='clear'),{})
            frames = int(round(float(h['seconds'])*30)) if h else None
            comparison.update({arm+'_frames':frames,arm+'_result':r['reason'] or 'complete',
                               arm+'_budget':900-int(r['prehome_frame'])-frames if h else None})
        if key[0]['verified']=='1':
            assert comparison['focus_frames']-comparison['settle_frames']==9
            a,b = (next(x for x in homes[t,k] if x['method']=='direct') for k in ('focus','settle'))
            assert b['recheck']=='clear' and int(b['removed'])==9
            for name in ('v','a','jerk'):
                assert a[name]==b[name]
        side.append(comparison)
    write(OUT/'timing.csv',side)


def check_bounds():
    audits = read(OUT/'settle/sensing.csv')
    witness = []
    for t in TRACKS:
        sweep = [r for r in audits if r['original']==t and r['kind']=='sweep']
        targets = [r for r in sweep if r['planned']=='0']
        if targets:
            assert all(r['upper_mm'] and float(r['upper_mm'])<0 and r['link']=='shoulder' for r in targets)
            assert all(float(r['lower_mm'])<=float(r['upper_mm'])+1e-8 for r in targets)
            witness.append(dict(track=t,rejected=len(targets),
                       best_lower_mm=max(float(r['lower_mm']) for r in targets),
                       best_upper_mm=max(float(r['upper_mm']) for r in targets),
                       obstacle='measured_buffered_bin',link='shoulder'))
    write(OUT/'witness.csv',witness)


def summarize():
    rows, options, homes = load()
    compare_returns(rows, homes)
    check_bounds()
    summary, paired = [], []
    for arm in ARMS:
        current = [rows[t,arm] for t in TRACKS]
        stats = {k:sum(int(r[k]) for r in current) for k in
                 ('plan','gate','lift','hold','transfer','opened','withdraw','verified','seated60',
                  'placed','home','home15','strict_complete','recovered','collision','unexpected','drop')}
        summary.append(dict(arm=arm,n=len(current),**{k:sum(int(r[k])>0 for r in current)
                for k in ('n_T2','n_T4')},**stats,
                peak_pad_n=max(float(r['peak_pad_n']) for r in current),
                peak_load_n=max(float(r['peak_load_n']) for r in current),
                wall_s=sum(float(r['wall_s']) for r in current),
                reasons=json.dumps(Counter(r['reason'] or 'complete' for r in current))))
        for t in TRACKS:
            r = rows[t,arm]
            candidates = options[t,arm]
            selected = next((x['choice'] for x in candidates if x['selected']=='1'),'')
            home = next((x for x in homes[t,arm] if x['status']=='clear'),{})
            paired.append(dict(track=t,arm=arm,selected=selected,
                offsets=len(candidates),planned=sum(x['planned']=='1' for x in candidates),
                best_mm=max((float(x['clear_mm']) for x in candidates if x['clear_mm']),default=None),
                candidates=json.dumps(Counter({i['choice']:i['reason'] for i in candidates}.values())),
                home_method=home.get('method'),home_mm=home.get('clearance_mm'),
                **{k:r.get(k) for k in ('n_T2','n_T4','plan','gate','hold','transfer','verified',
                   'seated60','placed','home','strict_complete','recovered','stop','failure','reason',
                   'live_mm','sim_s','home_time','peak_pad_n','peak_load_n','veto','wall_s')}))
    write(OUT/'summary.csv',summary)
    write(OUT/'paired.csv',paired)
    print(*summary,sep='\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        runs = [import_run(Path(sys.argv[1]),job,v) for job,v in JOBS.items()]
        save(OUT/'runs.json',dict(base='94c8f3edde69e42d99fd775ccbd5c8efce3aaa95',kaggle=runs,
            local=dict(python=platform.python_version(), versions={k:version(k) for k in
                  ('mujoco','numpy','scipy','torch','matplotlib')})))
    summarize()
