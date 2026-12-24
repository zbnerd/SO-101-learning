"""Ubuntu MuJoCo, display-only FK. Teacher overlay is always marked post-hoc."""
import argparse
from collections import defaultdict
import json
from unittest.mock import patch

import numpy as np
from phase09_range_viewer import show,ASSETS
from phase09_goal_viewer import Display
from phase09_sight_protocol import layout,START
from phase09_payload_protocol import fingerprint
from phase10_aff_collect import rows
from phase10_aff_viewer import quat
from phase10_zone_cpu import OUT


def bank(job):
    lookup=defaultdict(list)
    meta={}
    forecasts={}
    reduced={}
    plans=defaultdict(list)
    detail=OUT/'zo-fit/display.csv'
    if job=='zo-bank' and detail.exists():
        reduced={a['seed']:a for a in rows(detail)}
        forecasts={(a['seed'],a['action']):a for a in rows(OUT/'zo-fit/forecast.csv') if a['model']=='sage'}
    for a in rows(OUT/job/'scenes.csv'):
        if job=='zo-probe' or a['seed'] in reduced:
            meta[a['seed']]=a
    for a in rows(OUT/job/'choices.csv'):
        if a['seed'] in meta:
            lookup[a['seed'],a['mode']].append(a)
    for name in ('zo-dev','zo-search'):
        if (OUT/name/'tree.csv').exists():
            for a in rows(OUT/name/'tree.csv'):
                plans[a['seed']].append(a)
    tracks={}
    for (s,method),options in lookup.items():
        m=meta[s]
        seed=int(s)
        key=m['group']
        with patch.dict(START,{key:seed}):
            scene=layout(key,seed)
        assert m['scene']==fingerprint(scene)
        x=np.array(json.loads(m['features']))
        tracks[seed,method]=dict(meta=dict(m,shape=scene.shape),options=options,method=method,
            bin=np.r_[scene.dest[:2],0.,quat(scene.dest[2])],cube=np.array([[*scene.cube[:2],.0145,*quat(0)]]),
            time=[0.],q=x[None,:6],velocity=x[None,6:12],details=reduced.get(s,{}),tree=plans[s],
            forecasts={r['action']:forecasts.get((s,r['action'])) for r in options})
    return tracks


class Player:
    start_camera='F'
    paused=True
    index=0

    def __init__(self,tracks):
        self.tracks=tracks
        self.keys=sorted(tracks)
        self.seeds=sorted({k[0] for k in self.keys})
        self.actual=True
        self.graph=True
        self.grid=True
        self.choice=0
        self.focus=[seed for seed in self.seeds if (seed,'interval') in tracks and
                    tracks[seed,'original']['options'][0]['gate']=='blind_zone' and
                    any(r['gate']=='clear' for r in tracks[seed,'interval']['options'])]
        self.select((self.focus or self.seeds)[0],'interval')

    def select(self,s,method):
        self.track_key=(s,method) if (s,method) in self.tracks else (s,'original')
        self.data=self.tracks[self.track_key]
        self.group=self.data['meta']['group']
        self.choice%=len(self.data['options'])

    @property
    def demo(self):
        return '123S'*len(self.seeds)+'ONNOXXJJM'

    def key(self,k):
        s,m=self.track_key
        if k in '123':
            self.select(s,('original','fusion','interval')[int(k)-1])
        if k in 'AS':
            self.select(self.seeds[(self.seeds.index(s)+(1 if k=='S' else -1))%len(self.seeds)],m)
        if k=='M' and self.focus:
            self.select(next((i for i in self.focus if i>s),self.focus[0]),m)
        if k=='J':
            self.choice=(self.choice+1)%len(self.data['options'])
        if k=='O':
            self.grid=not self.grid
        if k=='N':
            self.graph=not self.graph
        if k=='X':
            self.actual=not self.actual

    def tick(self,dt):
        pass

    def overlay(self):
        r=self.data
        a=r['options'][self.choice]
        left=[f'Post-hoc   {self.track_key[0]}   {self.group}    {r["method"]}',
              f'{a["action"]}   {a["gate"]}    {a["blocking_link"]}',
              f'Preview min (mm)  {a.get("min_mm","")[:7]}   /   required > 8',
              'Observation issued' if a['issued']=='1' else 'Preview only']
        if self.actual:
            left.append('Teacher at inspected pose  '+a.get('oracle_minimum_mm','')[:7]+' mm  '+a.get('oracle_status',''))
        if r['details']:
            left.append('Depth map   red occupied   grey unknown')
            left.append('FK dots = planned path / not executed poses')
        else:
            left.append('HOME + proposed endpoint (no voxel export)')
        right=['Candidate    gate    predicted gate / confirm']
        for i,b in enumerate(r['options']):
            pred=r['forecasts'][b['action']]
            tag=f"{float(pred['p_gate']):.2f} / {float(pred['p_confirm']):.2f}" if pred else 'n/a'
            right.append(f'{"*" if self.choice==i else " "} {b["action"]}   {b["gate"]}   {tag}')
        for edge in r['tree'][:5]:
            right.append(f"{edge['parent']} > {edge['node']}  {edge['action']}   {edge['gate']}")
        return [(None,0,'\n'.join(left),''),(None,1,'\n'.join(right),''),
                (None,2,'1 Original   2 Fusion   3 Interval   A/S Scene   M Recovered preview   J Option\n'
                        'X Teacher   O Map   N Graph   T/W/F Camera   No robot commands','')]


class Spatial(Display):
    def annotate(self,scene,player):
        kind=self.mj.mjtGeom
        def mark(pos,color,size=.003,typ=None):
            if scene.ngeom>=scene.maxgeom:
                return
            self.mj.mjv_initGeom(scene.geoms[scene.ngeom],typ or kind.mjGEOM_SPHERE,np.broadcast_to(
                np.array(size,float),(3,)).copy(),np.array(pos,float),np.eye(3).ravel(),np.array(color,np.float32))
            scene.ngeom+=1
        r=player.data
        if not player.actual:
            for j in range(scene.ngeom):
                g=scene.geoms[j]
                if g.objtype==self.mj.mjtObj.mjOBJ_GEOM and g.objid>=0 and self.m.body(
                        self.m.geom_bodyid[g.objid]).name in ('square_bin','round_bin','block'):
                    g.rgba[3]=0
        row=r['options'][player.choice]
        info=r['details']
        path=[json.loads(row['q_end'])]
        if info:
            path=json.loads(info['paths'])[row['action']]
            if player.grid:
                for i,v in enumerate(info['map']):
                    if v=='0':
                        continue
                    mark([-.236+.024*(i//53),-.416+.016*(i%53),.002],
                         [1,.3,.1,.36] if v=='2' else [.38,.47,.61,.16],[.011,.007,.001],kind.mjGEOM_BOX)
                if info[r['method']]:
                    bound=np.array(json.loads(info[r['method']]))
                    theta=np.arange(len(bound))*2*np.pi/len(bound)
                    axes=np.array([np.cos(theta),np.sin(theta)])
                    xy=np.mgrid[-.24:.43:.004,-.41:.43:.004].reshape(2,-1).T
                    gap=(xy@axes-bound).max(1)
                    for pt in xy[abs(gap)<.002][::2]:
                        mark([*pt,.05],[1.,.81,.08,1.],.0026)
            if player.graph:
                nodes=np.array(json.loads(info['nodes']))
                for i,n in enumerate(nodes[:13]):
                    if n[11]:
                        mark(n[:3],[.1,.85,1.,.9],.005)
                        j=i-1 if 0<i<=7 else 7
                        for xyz in np.linspace(nodes[j,:3],n[:3],15):
                            mark(xyz,[.1,.78,1.,.7],.0014)
        d=self.mj.MjData(self.m)
        pads=[self.m.geom(k).id for k in ('left_pad','right_pad')]
        for q in path:
            d.qpos[self.qa]=q
            self.mj.mj_forward(self.m,d)
            mark(d.geom_xpos[pads].mean(0),[.1,.98,.55,.95] if row['gate']=='clear' else [1,.22,.12,.95])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--job',choices=('zo-probe','zo-bank'),default='zo-probe')
    cli.add_argument('--check',action='store_true')
    cli.add_argument("--loops",nargs="+",help="Pinned zo jobs with saved private replay bundles")
    cli.add_argument("--work",default="~/.local/state/so101/zo-recovery")
    args=cli.parse_args()
    if args.loops:
        from phase10_zone_replay import Path, Replay, ReplayDisplay, tracks
        show(Replay(tracks(Path(args.work).expanduser(),args.loops)),ASSETS,args.check,ReplayDisplay,"Phase 10.7/8 | Paired rollouts")
        raise SystemExit
    show(Player(bank(args.job)),ASSETS,args.check,Spatial,'10.7 / 10.8   |   Evidence & actions')
