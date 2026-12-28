"""Build a private, offline CPU notebook with versioned Kaggle Notebook Output inputs."""
import ast,base64,hashlib,io,json,sys,zipfile
from pathlib import Path
from phase109_collect import ROOT,PREV,OUT,digest

SOURCES={'phase09-region-test':1,'rpl-zo-proof':1,'rpl-zo-bank':1,'phase09-scale-gpu':2,
         'phase09-scene-check':1}
def render_inputs(base):
    # The new private CPU notebook needs only renderer poses. Exclude raw sensors and labels.
    from phase109_collect import verify,np
    spec=(base/'full/ok').read_text()
    ids,actions,poses=[],[],[]
    for f in sorted((base/'full').glob('*-forward.json')):
        data=json.loads(f.read_bytes())
        for x in verify(data,spec):
            if not x.get('arrived'): continue
            path=base/data['dir']/("turn-%s-%s.npz"%(x['seed'],x['action']))
            assert digest(path)==x['sha']
            with np.load(path,allow_pickle=False) as z:
                state=z['restore_after'][:189]
                assert np.array_equal(state[1:7],z['q'][-1])
            poses.append(state)
            ids.append(x['seed'])
            actions.append(x['action'])
    assert len(ids)==3337
    buf=io.BytesIO()
    np.savez_compressed(buf,pose=poses,seed=ids,action=actions)
    return buf.getvalue()

OCC = {f'occ{k}':f'solo{k}' for k in ('old','pair','prev','new')}


PRECHECK = ('preold','prepair','preprev','presolo','prenew')


RAY_REPLAY = {'raya':('preold','presolo'), 'rayb':('prepair','prenew'), 'rayc':('preprev',),
              'rayd':('raybase',)}


ROI_REPLAY = {'roia':('preold','presolo'), 'roib':('prepair','prenew'),
              'roic':('preprev','raybase'), 'roid':('roibase',)}


def roi_parent(name):
    folder = {'raybase':'rays', 'roibase':'roi'}.get(name,'precheck')
    return ROOT/f'results/phase10-{folder}-v1'/name


CROSS_FAILED = ('crosshide','crossmore','crossa','crossb','crossc','crossnew')
CROSS_RUNS = dict(sidenew='cross')
GAP_DEV=('gapdeva','gapdevb','gapdevc','gapdevd')
GAP_TEST=('gapbasea','gapbaseb','gapnewa','gapnewb')
GAP_JOBS=GAP_DEV+GAP_TEST
SHADE_RUNS=('shadebase','shaderepair','shadekeepa','shadekeepb','shadekeepc','shadefresh')
PAIRED = ('fsmorigin','truthone','truthtwo')
MONO_BATCHES = ('monoone','monotwo','monothree','monofour','monopair')
SIDE_BATCHES = ('sidefirst','sidenext','sidelast')
CROSS_ORIGINAL = dict(crossa='roi',crossb='glimpse',crossc='twin',crossnew='cross')


SHADE_RETRY={'shadefull':'shadetrial','shadefix':'shaderepair',
             **{'shadesafe'+k:'shadekeep'+k for k in 'abc'}}


def source_path(job,name):
    if (job in (*SHADE_RETRY.values(),'shadeguard','shadewide','shadecheck') and
            name in ('phase109_shade.py','phase109_shadeouter.py','phase109_shadepair.py')):
        return ROOT/'results/phase10-shade-v1/rejected'/(name+'.txt')
    if job in CROSS_FAILED and name=='phase109_cross.py':
        return ROOT/'results/phase10-cross-v1/rejected/phase109_cross.py.txt'
    return ROOT/'research'/name


SPAN_RUNS = {'spana':'roi','spanb':'glimpse','spanc':'twin','spannew':'span'}


TWIN_RUNS = ('twinold','twinprev','twinnew')


def measured_parents():
    inputs={}
    for job,group in zip(('spana','spanb','spanc','spannew','crossbase'),('roi','glimpse','twin','span','cross')):
        parent='cross' if job=='crossbase' else 'span'
        root=ROOT/f'results/phase10-{parent}-v1'/job
        data=json.loads((ROOT/f'results/phase10-{group}-v1/fixtures.json').read_bytes())
        meta=json.loads((root/'run.json').read_bytes())
        inputs[job]=dict(source=meta['id']+'/'+str(meta['version']),
                         files={k:meta['metrics'][k] for k in ('receipts.csv','setup.json','sensing.csv')},
                         calibration=[e['seed'] for e in data['positive']],
                         development=[e['seed'] for e in data['random']])
    return inputs


def eye_parents():
    import csv
    root=ROOT/'results/phase10-clearance-v1'
    with (root/'paired.csv').open() as f:
        pairs=list(csv.DictReader(f))
    result={}
    for job in (*GAP_DEV,*GAP_TEST[2:]):
        meta=json.loads((root/job/'run.json').read_bytes())
        result[job]=dict(source=meta['id']+'/'+str(meta['version']),
            seeds=[int(r['seed']) for r in pairs if r['candidate_source']==job and r['proxy_122']=='passable'],
            files={k:meta['metrics'][k] for k in ('receipts.csv','trials.csv','stages.csv','sensing.csv','setup.json')})
    return result


def contact_parents():
    import csv
    parent=ROOT/'results/phase10-clearance-v1'
    seeds=set()
    for job in GAP_TEST:
        with (parent/job/'trials.csv').open() as f:
            seeds.update(int(r['seed']) for r in csv.DictReader(f) if r['collision']=='1')
    result={}
    for job in GAP_TEST:
        with (parent/job/'trials.csv').open() as f:
            same=seeds.intersection(int(r['seed']) for r in csv.DictReader(f))
        if same:
            meta=json.loads((parent/job/'run.json').read_bytes())
            result[job]=dict(source=meta['id']+'/'+str(meta['version']),seeds=sorted(same),
                             files={k:meta['metrics'][k] for k in ('receipts.csv','trials.csv','setup.json')})
    return result


def bundle(job,sim_request=None):
    source_job=job
    job=SHADE_RETRY.get(job,job)
    r=ROOT/'research'
    files={}
    def add(name):
        if name in files or not (r/name).exists(): return
        files[name]=source_path(source_job,name).read_bytes()
        for n in ast.walk(ast.parse(files[name])):
            for module in ([n.module] if isinstance(n,ast.ImportFrom) else
                           [k.name for k in n.names] if isinstance(n,ast.Import) else []):
                if module and module.startswith('phase'): add(module+'.py')
    if job in ('sim','simshade'):
        from phase109_sim import request
        add(f'phase109_{job}.py')
        files['request.json']=json.dumps(request(**(sim_request or {}))).encode()
    elif job in ('eyeprobe','shadeprobe'):
        add(f'phase109_{job}.py')
        files['parents.json']=json.dumps(eye_parents()).encode()
    elif job=='gapcontact':
        add('phase109_gapcontact.py')
        files['parents.json']=json.dumps(contact_parents()).encode()
    elif job in ('panlogs','pancamera'):
        add('phase109_pancamera.py' if job=='pancamera' else 'phase109_metrology.py')
        parents=measured_parents()
        if job=='pancamera':
            for name,data in parents.items():
                group='cross' if name=='crossbase' else 'span'
                data['files']['stages.csv']=digest(ROOT/f'results/phase10-{group}-v1'/name/'stages.csv')
        files['parents.json']=json.dumps(parents).encode()
    elif job in ('shadeguard','shadewide','shadecheck'):
        add(f'phase109_{job}.py')
        files['fixtures.json']=(ROOT/'results/phase10-shade-v1/shaderepair.json').read_bytes()
    elif job=='shadetrial':
        add('phase109_shadetrial.py')
        files['fixtures.json']=(ROOT/'results/phase10-shade-v1/shadetrial.json').read_bytes()
    elif job in SHADE_RUNS:
        add('phase109_shadebase.py' if job=='shadebase' else 'phase109_shaderun.py')
        files['fixtures.json']=(ROOT/'results/phase10-shade-v1'/(job+'.json')).read_bytes()
    elif job in GAP_JOBS:
        add('phase109_gaprun.py')
        files['fixtures.json']=(ROOT/'results/phase10-clearance-v1'/(job+'.json')).read_bytes()
    elif job in PAIRED:
        add('phase109_fsmorigin.py' if job=='fsmorigin' else 'phase109_truthrun.py')
        if job=='fsmorigin':
            frozen=json.loads((ROOT/'results/phase10-loop-v1/freeze.json').read_bytes())
            for name in files:
                if name.startswith(('phase09_', 'phase10_loop_')):
                    assert digest(r/name)==frozen['sources'][name],name
    elif job in MONO_BATCHES:
        add('phase109_monobatch.py')
    elif job in SIDE_BATCHES:
        add('phase109_crossbatch.py')
    elif job in ('sidehide','sidemore'):
        add('phase109_cross'+job[4:]+'.py')
    elif job in (*CROSS_RUNS,*CROSS_ORIGINAL):
        add('phase109_crossrun.py')
    elif job in SPAN_RUNS:
        add('phase109_spanrun.py')
    elif job in TWIN_RUNS:
        add('phase109_twinrun.py')
    elif job in ROI_REPLAY:
        add('phase109_roiprobe.py')
        required = ('trials.csv','receipts.csv','sensing.csv','setup.json')
        files['parents.json'] = json.dumps({k:{f:digest(roi_parent(k)/f) for f in required}
            for k in ROI_REPLAY[job]}).encode()
    elif job in RAY_REPLAY:
        add('phase109_rayprobe.py')
        folder = ROOT/'results'/('phase10-rays-v1' if job=='rayd' else 'phase10-precheck-v1')
        required = ['trials.csv','receipts.csv','sensing.csv','setup.json']
        if job!='rayd':
            required.append('probes.csv')
        files['parents.json'] = json.dumps({k:{f:digest(folder/k/f) for f in required}
            for k in RAY_REPLAY[job]}).encode()
    elif job in OCC:
        add('phase109_occlude.py')
        old = OCC[job]
        root = ROOT/'results/phase10-solo-v1'/old
        files['replay.json'] = json.dumps(dict(source=old,version=1,
            files={k:digest(root/k) for k in ('trials.csv','sensing.csv','receipts.csv','setup.json')})).encode()
    else:
        add(f'phase109_{job}.py')
    add('phase109_evidence.py')
    files['allocation.json']=(PREV/'zo-bank.json').read_bytes()
    posture = job in PRECHECK or job in ('prebase','raybase','raynew','roibase','roinew') or job in ('posture','postbase','postx','posty','postcontrol','firstobs',
                      'viewbase','viewpair','viewnew','floorold','floorpair','floorbase','floornew',
                      'soloold','solopair','soloprev','solonew','solobank')
    if job in GAP_JOBS or job in SHADE_RUNS or job in ('shadetrial','sim','simshade','shadeguard','shadewide','shadecheck'):
        posture=True
    if job in PAIRED:
        posture=job!='fsmorigin'
        files['fixtures.json']=(ROOT/'results/phase10-paired-v1'/(job+'.json')).read_bytes()
    if job in PRECHECK:
        add('phase109_preprobe.py')
    if job in MONO_BATCHES:
        posture = True
        files['fixtures.json']=(ROOT/'results/phase10-mono-v1'/(job+'.json')).read_bytes()
    if job in SIDE_BATCHES:
        posture = True
        files['fixtures.json']=(ROOT/'results/phase10-cross-v1'/(job+'.json')).read_bytes()
    if job in (*CROSS_RUNS,*CROSS_FAILED,'crossbase','sidehide','sidemore'):
        posture = True
        cohort = dict(crosshide='span',sidehide='span',**CROSS_RUNS,**CROSS_ORIGINAL).get(job,'cross')
        filename = dict(crosshide='hidden',crossmore='more',sidehide='hidden',sidemore='more').get(job,'fixtures')
        files['fixtures.json']=(ROOT/f'results/phase10-{cohort}-v1/{filename}.json').read_bytes()
    if job in (*SPAN_RUNS,'spancover','spanprobe','spanbase','spanhide'):
        posture = True
        cohort = dict(spancover='glimpse',spanprobe='twin',**SPAN_RUNS).get(job,'span')
        filename = dict(spancover='challenge',spanprobe='pairs',spanhide='hidden').get(job,'fixtures')
        files['fixtures.json']=(ROOT/f'results/phase10-{cohort}-v1/{filename}.json').read_bytes()
    if job in (*TWIN_RUNS,'twinbase','twincover','twinprobe'):
        posture = True
        cohort = {'twinold':'roi','twinprev':'glimpse','twincover':'glimpse'}.get(job,'twin')
        filename = {'twincover':'challenge','twinprobe':'pairs'}.get(job,'fixtures')
        files['fixtures.json']=(ROOT/f'results/phase10-{cohort}-v1/{filename}.json').read_bytes()
    if job=='glimpseshield':
        posture = True
        data = ROOT/'results/phase10-glimpse-v1'
        controls = json.loads((data/'review.json').read_bytes())['controls']
        positive = [item for source in (ROOT/'results/phase10-roi-v1/fixtures.json',
                   data/'fixtures.json',data/'challenge.json')
                   for group in json.loads(source.read_bytes()).values() for item in group]
        files['fixtures.json']=json.dumps(dict(controls=controls,positive=positive)).encode()
    if job in ('glimpseplain','glimpsecover'):
        posture = True
        files['fixtures.json']=(ROOT/'results/phase10-glimpse-v1/challenge.json').read_bytes()
    if job=='glimpsefix':
        posture = True
        files['fixtures.json']=(ROOT/'results/phase10-glimpse-v1/review.json').read_bytes()
    if job in ('glimpsebase','glimpsenew','glimpseold'):
        posture = True
        cohort = 'roi' if job=='glimpseold' else 'glimpse'
        files['fixtures.json']=(ROOT/f'results/phase10-{cohort}-v1/fixtures.json').read_bytes()
    if job in ('roibase','roinew'):
        files['fixtures.json']=(ROOT/'results/phase10-roi-v1/fixtures.json').read_bytes()
    if job in ('raybase','raynew'):
        files['fixtures.json']=(ROOT/'results/phase10-rays-v1/fixtures.json').read_bytes()
    if job in ('prenew','prebase'):
        files['fixtures.json']=(ROOT/'results/phase10-precheck-v1/fixtures.json').read_bytes()
    if job in ('solonew','solobank','presolo'):
        files['fixtures.json']=(ROOT/'results/phase10-solo-v1/fixtures.json').read_bytes()
    if job in ('floorbase','floornew','soloprev','preprev'):
        files['fixtures.json']=(ROOT/'results/phase10-floor-v1/fixtures.json').read_bytes()
    if job in ('viewbase','viewnew','floorpair','solopair','prepair'):
        files['fixtures.json']=(ROOT/'results/phase10-views-v1/fixtures.json').read_bytes()
    if posture:
        files['posture.json']=(ROOT/'results/phase10-posture-v1/protocol.json').read_bytes()
    if posture or job in ('refusals','distance','recovery','focus','via','settle'): files['proof_alloc.json']=(PREV/'zo-proof.json').read_bytes()
    if job=='replica': files['centers.json']=json.dumps(json.loads((OUT/'scenes/train.json').read_bytes())['templates']).encode()
    files['protocol.json']=(ROOT/'results/phase09-pair-v1/protocol.json').read_bytes()
    files['records.json']=json.dumps(json.loads((PREV/'zo-bank/runtime.json').read_bytes())['config']).encode()
    gpu=json.loads((ROOT/'results/phase09-scale-v1/runs.json').read_bytes())['versions'][0]
    region=ROOT/'results/phase09-multi-v1'
    pins={'sources':SOURCES,'region':{k:digest(region/k) for k in ('locations.csv','regions.json')},
          'gpu':{k:v for k,v in gpu['outputs'].items() if k.endswith('_100.pt') or k=='scale_gpu.json'},
          'tracks':json.loads((OUT/'old/audit.json').read_bytes())['transport']['tracks']}
    for key in ('zo-bank','zo-proof'):
        pins[key]=json.loads((PREV/key/'run.json').read_bytes())['sha256']
    if job=='endpoint': files['poses.npz']=render_inputs(Path(sys.argv[3]))
    if job=='knots':
        pins['route_sha']=json.loads((PREV/'zo-fit/runtime.json').read_bytes())['weights']
        pins['sources']={**SOURCES,'rpl-zo-fit':1}
    files['pins.json']=json.dumps(pins).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for key,v in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(key),v,compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()

def build(work,job,sim_request=None):
    payload=bundle(job,sim_request)
    key='so101-phase109-'+job
    meta=dict(id='geekdele/'+key,title='SO101 Phase109 '+job.title(),code_file=key+'.ipynb',
              language='python',kernel_type='notebook',is_private=True,enable_gpu=False,
              enable_tpu=False,enable_internet=False,dataset_sources=[],competition_sources=[],
              docker_image=json.loads((PREV/'zo-bank/run.json').read_bytes())['docker'],
              kernel_sources=[f'geekdele/so101-{k}/{v}' for k,v in SOURCES.items()])
    if job in ('eyeprobe','shadeprobe'):
        meta['kernel_sources']=[v['source'] for v in eye_parents().values()]
    if job=='gapcontact':
        meta['kernel_sources']=[v['source'] for v in contact_parents().values()]
    if job in ('panlogs','pancamera'):
        meta['kernel_sources']=[v['source'] for v in measured_parents().values()]
    if job in ROI_REPLAY:
        meta['kernel_sources'].extend('geekdele/so101-phase109-'+parent+'/1' for parent in ROI_REPLAY[job])
    if job in RAY_REPLAY:
        meta['kernel_sources'].extend('geekdele/so101-phase109-'+parent+'/1' for parent in RAY_REPLAY[job])
    if job in OCC:
        meta['kernel_sources'].append('geekdele/so101-phase109-'+OCC[job]+'/1')
    if job=='knots': meta['kernel_sources'].append('geekdele/so101-rpl-zo-fit/1')
    setup=f"""from pathlib import Path
import base64,hashlib,io,os,subprocess,sys,zipfile
w=Path('/kaggle/temp/phase109')
w.mkdir(exist_ok=True,parents=True)
b=base64.b64decode({base64.b64encode(payload).decode()!r})
assert hashlib.sha256(b).hexdigest()=='{hashlib.sha256(payload).hexdigest()}'
zipfile.ZipFile(io.BytesIO(b)).extractall(w)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',LP_NUM_THREADS='1')
"""
    script = 'occlude' if job in OCC else job
    if job=='panlogs': script='metrology'
    if job in GAP_JOBS: script='gaprun'
    if job in SHADE_RUNS[1:] or job in SHADE_RETRY: script='shaderun'
    if job=='shadefull': script='shadetrial'
    if job in PAIRED[1:]: script='truthrun'
    if job in MONO_BATCHES: script='monobatch'
    if job in SIDE_BATCHES: script='crossbatch'
    if job in (*CROSS_RUNS,*CROSS_ORIGINAL): script='crossrun'
    if job in ('sidehide','sidemore'): script='cross'+job[4:]
    if job in SPAN_RUNS: script='spanrun'
    if job in TWIN_RUNS: script='twinrun'
    if job in RAY_REPLAY: script='rayprobe'
    if job in ROI_REPLAY: script='roiprobe'
    run=f"subprocess.run([sys.executable,'-u','phase109_{script}.py','look109'],cwd=w,check=True)"
    if job in PRECHECK:
        run += "\nsubprocess.run([sys.executable,'-u','phase109_preprobe.py'],cwd=w,check=True)"
    cells=[dict(cell_type='markdown',metadata={},source='# Phase 10.9 · '+job+'\n비공개 CPU 전용. 버전과 SHA-256을 검증하고 읽기 전용으로 사용한다. 학습과 실기 제어는 없다.')]
    for source in [setup,run]:
        cells.append(dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=source))
    work.mkdir(parents=True,exist_ok=True)
    (work/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    (work/meta['code_file']).write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,
            metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)))
    print(key,len(payload),hashlib.sha256(payload).hexdigest())

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[2] in ('sim','simshade'):
        if len(sys.argv)!=5:
            raise SystemExit('phase109_book.py DIR (sim|simshade) FIRST_SEED COUNT')
        build(Path(sys.argv[1]),sys.argv[2],dict(start=int(sys.argv[3]),count=int(sys.argv[4])))
    else:
        build(Path(sys.argv[1]),sys.argv[2])
