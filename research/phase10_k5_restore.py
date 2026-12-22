"""Optional Kaggle-only import of sealed checkpoints after an interrupted block."""
from hashlib import sha256
from pathlib import Path
import json
import shutil
from zipfile import ZipFile


def copy_verified(source,target,expected):
    if target.exists():
        source.close()
        if sha256(target.read_bytes()).hexdigest()!=expected:
            raise ValueError(target)
        return
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_suffix(target.suffix+'.partial')
    with source as inp,tmp.open('wb') as output:
        shutil.copyfileobj(inp,output)
    if sha256(tmp.read_bytes()).hexdigest()!=expected:
        raise ValueError(tmp)
    tmp.replace(target)


def restore(allocation,job,source,out=Path('/kaggle/working')):
    """Run before the original notebook's final cell. Never accept an unrelated allocation."""
    data=allocation.read_bytes()
    plan=json.loads(data)['jobs'][job]
    count=0
    for scene in plan:
        for arm in scene['arms']:
            track=f"{scene['group']}_{scene['seed']}_{arm}"
            marker=Path('verified')/(track+'.json')
            if not (source/marker).is_file():
                continue
            buf=(source/marker).read_bytes()
            record=json.loads(buf)
            if record['spec']!=sha256(data).hexdigest():
                raise ValueError('Different allocation')
            row,receipt=record['tables'][0][0],record['tables'][7][0]
            block=Path('blocks')/f"{job}-{scene['seed']}-{arm}"
            if (row['track'],row['scene'],receipt['track'],receipt['path'])!=(track,scene['scene'],track,str(block)):
                raise ValueError('Unexpected checkpoint')
            for f,k in [('payload.zst','payload'),('index.json','index')]:
                copy_verified((source/block/f).open('rb'),out/block/f,receipt[k])
            frame=track+'.npz'
            if (source/frame).exists():
                copy_verified((source/frame).open('rb'),out/frame,row['sha256'])
            else:
                with ZipFile(source/'full.zip') as z:
                    copy_verified(z.open(frame),out/frame,row['sha256'])
            copy_verified((source/marker).open('rb'),out/marker,sha256(buf).hexdigest())
            count+=1
    return count
