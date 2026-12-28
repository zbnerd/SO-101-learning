"""Build 1 s action targets from version-pinned local RGB shards. Never use Test windows."""
from pathlib import Path
import hashlib
import json
import struct
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/phase10-action-v1'
SPLIT_SHA = 'f2fb0ee9e5976490b52785e07d68c44977c948f1268cfab483ebae6a1f8b0dfd'
PAST = np.arange(-15,1,3)
FUTURE = np.arange(1,31)
STRIDE = 15


def checked(f, expected):
    with f.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest()!=expected:
            raise ValueError('cache hash mismatch '+f.name)
    return f


def check_index(path):
    base=path/'cache'
    contract=json.loads((ROOT/'results/phase09-vault-v1/contract.json').read_text())['index']
    files={}
    for name,h in {**contract,'episode_split.json':SPLIT_SHA}.items():
        f,=base.rglob(name)
        files[name]=checked(f,h)
    ids=json.loads(files.pop('episode_split.json').read_text())['episode_ids']
    split={i:k for k,v in ids.items() for i in v}
    assert [len(ids[k]) for k in ('train','validation','test')]==[3493,437,437]
    assert sorted(split)==list(range(4367))
    timeline=files.pop('timeline.npz')
    blocks=[]
    for i,p in enumerate(sorted(files.values(), key=lambda p:p.name),1):
        index=json.loads(p.read_text())
        assert index['complete'] and index['format']=='dual-rgb-u8-zstd-v1'
        for b in index['blocks']:
            name=f"rgb-{b['index']:03d}.bin"
            n,h=dict(index['files'])[name]
            assert b['index']==len(blocks)
            blocks.append((b,p.parent,dict(part=i,name=name,bytes=n,sha256=h)))
    assert len(blocks)==289
    return blocks, split, timeline


def selection(blocks, starts, task):
    # Select by instruction only. Never inspect held-out camera or command values.
    sequence=task[starts[:-1]]
    pure=[b['index'] for b,_,_ in blocks if (sequence[slice(*b['episodes'])]==0).all()]
    selected=[pure[j] for j in np.linspace(0,len(pure)-1,24,dtype=int)]
    # Separate instruction stress test, only Validation; no fit or checkpoint selection.
    return selected+[101]


def windows(start,stop,tid,task,stamp):
    ix=np.arange(start-PAST[0],stop-FUTURE[-1],STRIDE)
    span=ix[:,None]+np.arange(PAST[0],FUTURE[-1]+1)
    valid=(tid[span]==task).all(1) & (abs(np.diff(stamp[span],axis=1)-1/30)<1e-4).all(1)
    return ix[valid]


def reduce_rgb(pair):
    # Preserve both fields of view. Mean-pool 4x4, retain ordered RGB channels.
    return ((pair.reshape(2,24,4,32,4,3).sum((2,4),dtype=np.uint16)+8)//16).astype(
        np.uint8).transpose(0,3,1,2)


def collect(root):
    from phase10_rpl_real import tile
    from phase109_recovery_score import write, save
    blocks,split,timeline=check_index(root)
    with np.load(timeline,allow_pickle=False) as raw:
        starts,tid,views,stamp=(raw[k] for k in ('starts','tid','views','stamp'))
        q,a=raw['q'],raw['a']
        assert len(starts)==4368 and starts[-1]==len(a)==len(q)==2465943
        assert np.array_equal(raw['ep'],np.arange(4367))
        meta=json.loads(raw['meta'].tobytes())
    selected=selection(blocks,starts,tid)
    save(OUT/'rgb_blocks.json',[blocks[i][-1] for i in selected])
    logs,rows,pairs=[],[],[]
    for j in selected:
        b,parent,index=blocks[j]
        path=checked(parent/index['name'],index['sha256'])
        assert path.stat().st_size==index['bytes']
        lo,hi=b['episodes']
        n=b['frames']
        assert starts[hi]-starts[lo]==n
        bad={e['index'] for e in b['issues']}
        with path.open('rb') as f:
            assert struct.unpack('<8sII',f.read(16))==(b'SO101Z01',n,64)
            offsets=np.frombuffer(f.read(8*((n+63)//64+1)),'<u8')
            assert offsets[0]==f.tell() and offsets[-1]==index['bytes'] and (np.diff(offsets.astype(int))>0).all()
            last=-1
            for ep in range(lo,hi):
                start,stop=starts[ep:ep+2]
                group=split[ep]
                log=dict(block=j,episode=ep,split=group,windows=0,black=0,reason='')
                logs.append(log)
                if group=='test':
                    log['reason']='protected'
                    continue
                label=38 if j==101 else 0
                if j==101 and (group!='validation' or tid[start]!=38):
                    log['reason']='outside_instruction_probe'
                    continue
                if not views[ep].all() or ep in bad:
                    log['reason']='bad_view'
                    continue
                tag='probe' if j==101 else group
                log.update(split=tag,task=label)
                for t in windows(start,stop,tid,label,stamp):
                    local=t-starts[lo]
                    k=local//64*64
                    if k!=last:
                        data=tile(f,offsets,k,n)
                        last=k
                    rgb=data[local-k]
                    if not rgb.any(axis=(1,2,3)).all():
                        log['black']+=1
                        continue
                    pairs.append(reduce_rgb(rgb))
                    rows.append((t,ep,tag))
                    log['windows']+=1
                log['reason']='used' if log['windows'] else 'no_valid_window'
        print('decoded',j,len(pairs),flush=True)
    write(OUT/'real_episodes.csv',logs)
    tick,episode,part=map(np.array,zip(*rows))
    assert all(split[int(i)]!='test' for i in episode)
    sensors=q[tick[:,None]+PAST]
    target=a[tick[:,None]+FUTURE]
    assert np.isfinite(sensors).all() and np.isfinite(target).all()
    np.savez(root/'clips.npz',time=tick,episode=episode,split=part,q=sensors,y=target,rgb=np.stack(pairs))
    save(OUT/'real_input.json',dict(hz=30,past=PAST.tolist(),future=FUTURE.tolist(),stride=STRIDE,
         task=meta['vocab']['0'],probe=meta['vocab']['38'],axes=meta['names'],split_sha=SPLIT_SHA,
         shapes=dict(rgb=[len(pairs),2,3,24,32],q=sensors.shape,target=target.shape),
         groups={s:dict(episodes=int(len(set(episode[part==s]))),windows=int((part==s).sum()))
                 for s in ('train','validation','probe','test')}))


if __name__=='__main__':
    collect(Path(sys.argv[1]))
