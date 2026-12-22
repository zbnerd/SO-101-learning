"""Build offline CPU studies or a user-run dual T4 draft against version-pinned outputs."""
from pathlib import Path
import sys
from phase10_zone_cpu import OUT,ROOT,load,save
from phase10_rpl_draft import create

BASE=['phase09_real_models','phase10_aff_metrics','phase10_zone_graph','phase10_zone_map',
      'phase10_zone_net','phase10_zone_route','phase10_zone_fit']


def build(work,job):
    gpu=job=='zo-dual'
    if job not in ('zo-fit','zo-dual'):
        raise KeyError(job)
    parent=OUT/('zo-fit' if gpu else 'zo-bank')
    card=load(parent/'run.json')
    kernels=[card['id']+'/'+str(card['version'])]
    if not gpu:
        weights=load(ROOT/'results/phase09-pair-v1/weights.json')
        kernels+=['geekdele/so101-bc-act-4367-offline/2','geekdele/so101-diffusion-4367-offline/2']
        cfg=dict(epochs=18,seed=803,data=card['sha256'],resume={
            k:weights[k+'_real4367']['resume'] for k in ('bc','act','diffusion')})
    else:
        cfg=dict(epochs=30,seeds=[811,821],training=load(parent/'runtime.json')['training'])
    folder=work/job
    create(folder,job,cfg,BASE+(['phase10_zone_dual'] if gpu else []),kernels,gpu=gpu,title='공간과 행동 후보')
    target=next(folder.glob('*.ipynb'))
    book=load(target)
    if gpu:
        book['cells'][-1]['source']='from phase10_zone_dual import monitor\nmonitor(work,config)'
    else:
        book['cells'][0]['source']='# Phase 10.7·10.8 비공개 CPU 훈련\n신규 Train 500장면에만 적합한다. 독립 평가를 연결하지 않는다.'
    save(target,book)


if __name__=='__main__':
    build(Path(sys.argv[1]),sys.argv[2])
