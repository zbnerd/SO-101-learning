"""Verify submitted cells, privacy, CPU, frozen source versions and retrieved metric files."""
import base64,hashlib,io,json,platform,re,sys,zipfile
from pathlib import Path
from importlib.metadata import version
from phase109_score import KG,OUT,save,digest
JOBS={'evidence':['mounts.json','archive.csv','verified.json','offsets.csv','proof.json'],
      'reobserve':['reobserved.csv','reobserved.json'],'refusals':['diagnosis.csv'],
      'distance':['tight.csv'],'knots':['knots.csv'],'endpoint':['endpoints.csv'],
      'replica':['replica.csv'],'policies':['expert.csv','inputs.csv','onset.csv','schedules.csv']}

def receipts(scratch):
    runs=[]
    for job,names in JOBS.items():
        root=scratch/'receipts'/job
        pull=json.loads((root/'kernel-metadata.json').read_bytes())
        sent=json.loads((scratch/job/'kernel-metadata.json').read_bytes())
        for k in ['id','is_private','enable_gpu','enable_internet','docker_image']:
            assert pull[k]==sent[k]
        assert pull['is_private'] and not (pull['enable_gpu'] or pull['enable_tpu'] or pull['enable_internet'])
        assert 'KernelWorkerStatus.COMPLETE' in (root/'status').read_text()
        assert sorted(pull['kernel_sources'])==sorted(k.rsplit('/',1)[0] for k in sent['kernel_sources'])
        def cells(p):
            book=json.loads((p/sent['code_file']).read_bytes())
            return [''.join(c['source']).strip() for c in book['cells'] if c['cell_type']=='code']
        source=cells(root)
        assert cells(scratch/job)==source
        raw=base64.b64decode(re.search(r"b64decode\('([^']+)'\)",source[0])[1])
        sha=hashlib.sha256(raw).hexdigest()
        assert sha in source[0]
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            pins=json.loads(z.read('pins.json'))
            assert sent['kernel_sources']==[f'geekdele/so101-{k}/{v}' for k,v in pins['sources'].items()]
        number=2 if job=='refusals' else 1
        for name in names:
            assert digest(scratch/f'{job}-v{number}'/name)==digest(KG/name)
        runs.append(dict(id=pull['id'],version=number,private=True,accelerator='CPU',internet=False,
             status='COMPLETE',docker=pull['docker_image'],inputs=sent['kernel_sources'],payload=sha,
             metrics={name:digest(KG/name) for name in names}))
    env={k:version(k) for k in ['numpy','scipy','mujoco','torch','matplotlib']}
    save(OUT/'runs.json',dict(base='17c4a4bef86fe7e89c684a9f1d3a93539441e404',
        local=dict(device='CPU',python=platform.python_version(),versions=env),kaggle=runs,
        attempts=[dict(job='refusals',version=1,status='ERROR',reason='Fusion.hooks forecast function has no generate'),
                  dict(job='replica',version=None,status='not_submitted',reason='CPU session limit until earlier jobs ended')]))
if __name__=='__main__': receipts(Path(sys.argv[1]))
