"""MuJoCo view of initial scenes, request sequences and measured branch results. No actuator."""
import argparse
from collections import defaultdict
import json
import numpy as np
from unittest.mock import patch

from phase09_range_viewer import show, ASSETS
from phase09_goal_viewer import Display
from phase09_sight_protocol import START, layout
from phase09_payload_protocol import fingerprint
from phase10_aff_decide import ACTIONS
from phase10_aff_cpu import OUT
from phase10_aff_collect import rows

ORDER=('A','B','C','D','E','repeat','rule4','rule_repeat')


def quat(yaw):
    return [np.cos(yaw/2),0,0,np.sin(yaw/2)]


def bank(test=True):
    part='test' if test else 'validation'
    scores=OUT/('aff-score' if test else 'aff-fit')
    traces=defaultdict(list)
    forecasts=defaultdict(dict)
    lookup={}
    for r in rows(scores/(part+'_steps.csv')):
        traces[int(r['seed']),r['policy']].append(r)
    for r in rows(scores/(part+'_forecast.csv')):
        forecasts[int(r['seed'])][r['action']]=r
    for r in rows(scores/(part+'_policies.csv')):
        lookup[int(r['seed']),r['policy']]=r
    meta={}
    arm=defaultdict(list)
    if not test and (OUT/'aff-turn/turns.csv').exists():
        for a in rows(OUT/'aff-turn/turns.csv'):
            arm[int(a['seed'])].append(a)
    live={}
    for k in 'abc':
        root=OUT/(('aff-test-' if test else 'aff-data-')+k)
        if test:
            live.update({int(r['seed']):r for r in rows(root/'live.csv')})
        for r in rows(root/'baseline.csv'):
            if r['split']==part:
                lookup[int(r['seed']),'A']=r
        for r in rows(root/'actions.csv'):
            if r['split']==part:
                meta[int(r['seed'])]=r
    tracks={}
    for seed,r in sorted(meta.items()):
        g=r['group']
        with patch.dict(START,{g:seed}):
            scene=layout(g,seed)
        assert fingerprint(scene)==r['scene']
        x=json.loads(r['features'])
        for policy in ORDER:
            key=(seed,policy)
            tracks[key]=dict(meta=r,look=arm[seed],live=live.get(seed),bin=np.array([*scene.dest[:2],0.,*quat(scene.dest[2])]),
                cube=np.array([[*scene.cube[:2],.0145,*quat(scene.cube[2])]]),
                q=np.array([x[:6]]),velocity=np.array([x[6:12]]),time=[0.],
                policy=lookup[key],trace=traces[key],forecast=forecasts[seed])
    return tracks


class Player:
    paused=True
    index=0
    start_camera='F'

    def __init__(self, tracks, seed=None):
        self.tracks=tracks
        self.seeds=sorted({s for s,p in tracks})
        self.changes=[s for s in self.seeds if self.hit(s,'E') and not self.hit(s,'D')]
        self.arm_cases=[s for s in self.seeds if any(x['success']=='1' for x in tracks[s,'E']['look'])]
        self.select(seed or (self.changes or self.arm_cases or self.seeds)[0],'E')

    def hit(self,s,p):
        return int(self.tracks[s,p]['policy']['success'])

    def select(self,s,p):
        self.track_key=s,p
        self.data=self.tracks[s,p]
        self.group=self.data['meta']['group']
        self.step=0

    @property
    def demo(self):
        return '12345678S'*len(self.seeds)+'5JJAR'

    def key(self,k):
        s,p=self.track_key
        if k in '12345678':
            self.select(s,ORDER[int(k)-1])
        elif k in 'AS':
            self.select(self.seeds[(self.seeds.index(s)+(1 if k=='S' else -1))%len(self.seeds)],p)
        elif k=='J':
            self.step=(self.step+1)%max(1,len(self.data['trace']))
        elif k=='R':
            self.step=0
        elif k=='M' and self.arm_cases:
            self.select(next((x for x in self.arm_cases if x>s),self.arm_cases[0]),'E')
        elif k=='I' and self.changes:
            self.select(next((x for x in self.changes if x>s),self.changes[0]),'E')

    def tick(self,dt):
        pass

    def overlay(self):
        s,p=self.track_key
        d=self.data
        choice=d['policy']
        trail=d['trace']
        first=d['meta']['before']
        left=[f'10.6   #{s}   {self.group}    {p}',f'HOME   {first}    Observation only',
              f'Target + bin   {choice["success"]}   {choice.get("result",choice.get("reason"))}']
        selected=''
        probs=[]
        if trail:
            selected=trail[self.step]['action']
            probs=json.loads(trail[self.step]['p'])
            left.extend(f'{">" if i==self.step else " "} {x["action"]}   {x["reason"]}' for i,x in enumerate(trail))
        elif p=='A':
            left.append(f'9y G   {choice["steps"]} look substeps')
        if d['look']:
            left.append('Separate LOOK trials')
            for row in d['look']:
                label=row['reason'] if row['steps']!='0' else row['preview']
                left.append(f"{row['action']}   {label}   {row['steps']} steps")
        if p=='E' and d['live']:
            row=d['live']
            left.append(f"Live   {row['result']}   {float(row['ms']):.0f} ms")
        right=['Action           '+('Next P' if probs else 'Initial LR')+'      Outcome']
        for j,a in enumerate(ACTIONS):
            r=d['forecast'][a]
            v=probs[j] if probs else float(r['success_logistic'])
            right.append(f'{"*" if a==selected else " "} {a:<14}  {v:5.1%}   {r["both"]}')
        footer=('1 G   2 Fixed+LR   3 Rule   4 Expanded+LR   5 History   6 Static retry   7 Fixed rule   8 Rule retry\n'
                'A/S scene   J next request   I retry gain   M arm (val)   T/W/F camera    Initial pose reconstruction    NO DISPATCH')
        return [(None,0,'\n'.join(left),''),(None,1,'\n'.join(right),''),(None,2,footer,'')]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--validation',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    player=Player(bank(not args.validation),args.seed)
    print(player.track_key,len(player.tracks),flush=True)
    show(player,ASSETS,args.check,Display,'Phase 10.6  |  View choices')
