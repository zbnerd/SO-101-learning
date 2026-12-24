"""Version-specific receipt for the two T4 session. Only scalar exports are local."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from phase09_adapt_archive import source
from phase10_zone_cpu import OUT,digest,save,load
from phase10_rpl_draft import create


def build(w):
    v,cells=source(w/'zo-dual2src')
    assert v['is_private'] and v['enable_gpu'] and v['machine_shape']=='NvidiaTeslaT4'
    assert cells==source(w/'zo-dual')[1]
    cfg=ast.literal_eval(next(x for x in cells if x.startswith('config='))[7:].splitlines()[0])
    jobs=[dict(kind=k,seed=s,name='zone_'+k+'_'+str(s)) for k in
          ('conditional','cvae','diffusion','graph_diffusion') for s in cfg['seeds']]
    inventory={line.split(',')[0] for line in (w/'inventory').read_text().splitlines() if line.startswith('zone_')}
    assert inventory=={a['name']+'-'+str(n)+'.pt' for a in jobs for n in (0,1)}
    metric=w/'zo-dual2out/dual.json'
    assert load(metric)['done']==240
    meta=dict(id=v['id'],version=2,manual=True,private=True,device=v['machine_shape'],settings=cfg,
              files=sorted(inventory),progress=load(metric))
    save(OUT/'zo-dual-v2.json',meta)
    spec=dict(progress=digest(metric),jobs=jobs,training=cfg['training'],
              signature=sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest())
    create(w/'zo-verify','zo-verify',spec,['phase10_zone_graph','phase10_zone_net','phase10_zone_verify'],
           [v['id']+'/2','geekdele/so101-rpl-zo-fit/1'],title='공간 행동 제안기 저장 검증')


if __name__=='__main__':
    build(Path(sys.argv[1]))
