"""Supplementary instruction shift after freezing both networks. Validation only."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from phase110_clips import OUT, windows, checked, reduce_rgb, check_index
from phase10_rpl_real import tile
from phase109_recovery_score import save, write
from phase110_layouts import read
from phase110_rgbpath import predict
from phase110_camera_check import ci


def run(root,mode):
    blocks,roles,timeline=check_index(root)
    with np.load(timeline) as raw:
        starts,tid,views,stamp=map(raw.__getitem__,('starts','tid','views','stamp'))
        vocab=json.loads(raw['meta'].tobytes())['vocab']
        q,a=raw['q'],raw['a']
    selected=[]
    for b,parent,h in blocks:
        # No image, command or error is involved in choosing the transfer sample.
        ids=[i for i in range(*b['episodes']) if roles[i]=='validation' and tid[starts[i]]!=0
             and vocab[str(tid[starts[i]])].endswith('in the plastic bin')]
        if len(ids)>=3 and b['index']!=101:
            selected.append((b,parent,h,ids))
    if mode=='index':
        save(OUT/'transfer_blocks.json',[x[2] for x in selected])
        return
    assert [x[2] for x in selected]==json.loads((OUT/'transfer_blocks.json').read_text())
    frames,ep,pix=[],[],[]
    for b,parent,h,ids in selected:
        with checked(parent/h['name'],h['sha256']).open('rb') as f:
            n=b['frames']
            f.seek(16)
            offsets=np.frombuffer(f.read(8*((n+63)//64+1)),'<u8')
            assert offsets[-1]==h['bytes']
            last=-1
            for code in ids:
                if not views[code].all() or any(z['index']==code for z in b['issues']):
                    continue
                start,stop=starts[code:code+2]
                for t in windows(start,stop,tid,tid[start],stamp):
                    local=t-starts[b['episodes'][0]]
                    k=local//64*64
                    if k!=last:
                        data=tile(f,offsets,k,n)
                        last=k
                    if not data[local-k].any((1,2,3)).all():
                        continue
                    frames.append(t)
                    ep.append(code)
                    pix.append(reduce_rgb(data[local-k]))
    t=np.array(frames)
    rgb=np.stack(pix)
    from phase110_clips import PAST,FUTURE
    ep=np.asarray(ep)
    x,y=q[t[:,None]+PAST],a[t[:,None]+FUTURE]
    models=read(OUT/'rgb_checkpoints.csv')
    values={'hold':np.broadcast_to(x[:,-1:],y.shape)}
    torch.set_num_threads(1)
    for method in ('state','rgb'):
        files=[checked(root/m['name'],m['sha256']) for m in models if m['method']==method and float(m['size'])==1]
        assert len(files)==2
        values[method]=np.mean([predict(p,x,rgb) for p in files],axis=0)
    rows=[]
    for code in sorted(set(ep)):
        mask=ep==code
        record=dict(episode=code,task=tid[starts[code]],instruction=vocab[str(tid[starts[code]])],n=int(mask.sum()))
        record.update({k:float(abs(v[mask]-y[mask]).mean()) for k,v in values.items()})
        rows.append(record)
    write(OUT/'transfer_episodes.csv',rows)
    write(OUT/'transfer_effect.csv',[dict(first=k,second='rgb',windows=len(ep),
         **ci(abs(values[k]-y),abs(values['rgb']-y),ep)) for k in ('state','hold')])


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
