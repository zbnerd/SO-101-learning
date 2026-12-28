"""Read-only, offline inference from calibrated foreground clouds. No command interface."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch

from phase110_data import END, STEP, OUT, pan_features, floor_features
from phase110_height import load as load_height
from phase110_learn import SEEDS, digest, load_model, outputs, sensor_input

HOME = np.array([0.,-1.03,1.03,.6,.047,.48])


def features(task,arch,top,side=None,goal=None):
    def checked(p):
        p = np.asarray(p)
        if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
            raise ValueError('expected a nonempty finite N by 3 calibrated foreground')
        return p
    col = int(arch!='cnn')
    if task=='pan':
        raw = pan_features(checked(top))[col][None]
    else:
        if np.shape(goal)!=(2,) or not np.isfinite(goal).all():
            raise ValueError('expected commanded xy in metres')
        views = (top,side) if task=='dual' else (top,)
        raw = np.stack([floor_features(checked(p),goal)[col] for p in views])[None,None]
    return sensor_input(task,arch,torch.from_numpy(raw))


class Shadow:
    """These scores estimate only the specific simulated event documented in the report."""
    def __init__(self,path,task):
        frozen = json.loads((OUT/'freeze.json').read_bytes())
        self.task = task
        self.arch = frozen['chosen'][task]
        load = load_height if self.arch=='fourier' else load_model
        self.models = []
        for seed in SEEDS:
            f = Path(path)/f'{task}_{self.arch}_{seed}.pt'
            if digest(f)!=frozen['files'][f.name]:
                raise ValueError('checkpoint mismatch')
            self.models.append(load(f))

    @torch.inference_mode()
    def forward(self,x):
        members = [outputs(self.task,m(x)) if self.task=='pan' else
                   dict(prob=m(x).sigmoid().numpy()) for m in self.models]
        return {k:np.mean([e[k] for e in members],axis=0) for k in members[0]}

    def __call__(self,q,top,side=None,goal=None):
        if np.shape(q)!=(6,) or not np.allclose(q,HOME,atol=1e-6,rtol=0):
            raise ValueError('training scope is HOME only')
        prediction = self.forward(features(self.task,self.arch,top,side,goal))
        if self.task=='pan':
            return dict(pan_rad=(END*STEP).tolist(),contact=prediction['prob'][0].tolist(),
                        gap_mm=prediction['gap'][0].tolist(),center_m=prediction['center'][0].tolist())
        return dict(occupied=float(prediction['prob'][0,0]))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('weights',type=Path)
    parser.add_argument('task',choices=['pan','top','dual'])
    parser.add_argument('packet',type=Path)
    args = parser.parse_args()
    model = Shadow(args.weights,args.task)
    with np.load(args.packet,allow_pickle=False) as packet:
        print(json.dumps(model(packet['q'],packet['top'],packet.get('side'),packet.get('goal'))))
