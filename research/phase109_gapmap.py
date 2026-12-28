"""Decode contacted geometries only if the local MuJoCo model matches the archived map."""
from hashlib import sha256
from pathlib import Path
import sys
from phase109_collect import ROOT,init,local_rig
from phase109_gapscore import OUT,read,verify,write


def decode(m,contacts):
    fingerprint=sha256(m.geom_bodyid.tobytes()).hexdigest()
    assert contacts and all(c['map_sha']==fingerprint for c in contacts)
    used=set()
    for c in contacts:
        for suffix in ('1','2'):
            i=int(c['geom'+suffix])
            assert int(m.geom_bodyid[i])==int(c['body'+suffix])
            used.add(i)
    return [dict(geom=i,name=m.geom(i).name,body_id=int(m.geom_bodyid[i]),
                 body=m.body(m.geom_bodyid[i]).name,map_sha=fingerprint) for i in sorted(used)]


if __name__=='__main__':
    verify('gapcontact')
    z,_,_=init(Path(sys.argv[1]).resolve(),ROOT/'.venv/so101-assets')
    with local_rig(z,False) as (t,_,_,_):
        write(OUT/'contact_map.csv',decode(t.m,read(OUT/'gapcontact/contact.csv')))
