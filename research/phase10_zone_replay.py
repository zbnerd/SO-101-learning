"""Private Kaggle 30 Hz replay, lazy sensor-free subset. Display only, no physics or control."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from phase09_goal_viewer import Display
from phase10_zone_report import OUT, rows, load, digest


def tracks(work,jobs):
    records={}
    for job in jobs:
        folder=OUT/job
        manifest=load(folder/'run.json')
        archive=work/(job+'out')/'replay.zip'
        with ZipFile(archive) as z:
            keys=set(z.namelist())
            assert z.testzip() is None
        grouped=defaultdict(lambda:defaultdict(list))
        for field in ('trials','choices','looks','requests','search','poses'):
            name=field+'.csv'
            if name not in manifest['sha256']:
                continue
            assert digest(folder/name)==manifest['sha256'][name]
            for r in rows(folder/name):
                grouped[r['track']][field].append(r)
        assert {n+'.npz' for n in grouped}==keys
        for name,info in grouped.items():
            row,=info['trials']
            key=(int(row['seed']),row['policy'])
            assert key not in records
            records[key]=dict(info=info,meta=row,zip=archive,entry=name+'.npz')
    for s in {k[0] for k in records}:
        assert len({v['meta']['initial'] for k,v in records.items() if k[0]==s})==1
    return records


class Replay:
    start_camera='F'
    paused=True
    routes=True
    index=0

    def __init__(self,records):
        self.tracks=records
        self.seeds=sorted({s for s,k in records})
        self.arms=sorted({k for s,k in records})
        self.focus=[]
        for seed in self.seeds:
            before=records[seed,'A']['meta']
            for key in reversed(self.arms[1:]):
                after=records[seed,key]['meta']
                if ((before['complete']=='0' and after['complete']=='1') or
                      (before['reason']=='blind_zone' and after['selected']=='1')):
                    self.focus.append((seed,key))
                    break
        self.select(*(self.focus or sorted(self.tracks))[0])

    def select(self,seed,arm):
        ref=self.tracks[seed,arm]
        self.track_key=seed,arm
        self.group=ref['meta']['group']
        with ZipFile(ref['zip']) as z,np.load(BytesIO(z.read(ref['entry']))) as f:
            self.data=dict(ref,**{k:f[k] for k in ('time','bin','state','q','velocity','command','cube')})
        self.index=0
        self.paused=True
        self.clock=0.
        self.choice=0
        for j,r in enumerate(ref['info']['choices']):
            if r['selected']=='1':
                self.choice=j
                break

    @property
    def demo(self):
        return (''.join(a+'Z' for a in self.arms)+'S')*len(self.seeds)

    def key(self,k):
        s,arm=self.track_key
        if k in self.arms:
            self.select(s,k)
        elif k in '123456789' and int(k)<=len(self.arms):
            self.select(s,self.arms[int(k)-1])
        elif k in 'QS':
            i=self.seeds.index(s)+(1 if k=='S' else -1)
            self.select(self.seeds[i%len(self.seeds)],arm)
        elif k=='M' and self.focus:
            self.select(*next((v for v in self.focus if v[0]>s),self.focus[0]))
        elif k==' ':
            self.paused=not self.paused
        elif k=='R':
            self.select(s,arm)
        elif k=='Z':
            self.index=len(self.data['time'])-1
            self.clock=self.data['time'][-1]
            self.paused=True
        elif k=='J':
            self.choice=(self.choice+1)%max(1,len(self.data['info']['choices']))
        elif k=='P':
            self.routes=not self.routes

    def tick(self,dt):
        if self.paused:
            return
        self.clock+=dt
        times=self.data['time']
        self.index=max(0,int(np.searchsorted(times,self.clock,side='right')-1))
        self.paused=self.index==len(times)-1

    def overlay(self):
        s,k=self.track_key
        a=self.data['meta']
        info=self.data['info']
        left=[f"Kaggle replay    {s}    {a['split']}    {a['group']}    arm {k}",
              f"{self.data['time'][self.index]:.2f} s   {self.data['state'][self.index]}",
              'Final   '+(a['reason'] or a['stop'])+f"   task {a['complete']}   strict {a['strict_complete']}"]
        for x in (info['looks']+info['search'])[-3:]:
            left.append(f"{x.get('gate') or x.get('status')}   {x.get('limiting','')}   {x.get('min_mm','')[:6]} mm")
        if info['choices']:
            c=info['choices'][self.choice]
            left.append(f"T5   {c['rank']}   {c['reason']}    selected {c['selected']}")
        right=['Observation search    gate / confirmation']
        for v in info['search'][:4]:
            right.append(f"{v['parent_node']} > {v['node']}    {v['gate']}    {v.get('p_gate','')[:5]} / {v.get('p_observe','')[:5]}")
        for v in info['requests'][-4:]:
            right.append(f"{v['phase']}   {v['result']}")
        return [(None,0,'\n'.join(left),''),(None,1,'\n'.join(right),''),
                (None,2,'A..I or 1..9 policy   Q/S scene   M recovery   Space play   R reset   Z end\n'
                 'J T5 candidate   P route   T/W/F camera   Green selected   Red alternative   Post-hoc only','')]


class ReplayDisplay(Display):
    def annotate(self,scene,player):
        if not player.routes:
            return
        info=player.data['info']
        if not info['choices']:
            return
        row=info['choices'][player.choice]
        color=[.1,.9,.65,.92] if row['selected']=='1' else [1.,.28,.13,.9]
        for point in info['poses']:
            if row['rank']!=point['rank'] or scene.ngeom>=scene.maxgeom:
                continue
            self.mj.mjv_initGeom(scene.geoms[scene.ngeom],self.mj.mjtGeom.mjGEOM_SPHERE,
                np.full(3,.0025),np.array([point[k] for k in 'xyz'],float),np.eye(3).ravel(),
                np.array(color,np.float32))
            scene.ngeom+=1
