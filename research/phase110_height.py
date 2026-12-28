"""Validation extension for thin inserts. No change to the already running training script."""
import argparse
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn

import phase110_learn as base


class HeightNet(base.Perception):
    """Same PointNet with a sinusoidal embedding of the depth-derived z coordinate."""
    def __init__(self,task,arch='fourier'):
        assert arch=='fourier' and task in ('top','dual')
        super().__init__(task,'pointnet')
        self.register_buffer('frequencies',torch.pi*torch.tensor([1.,2.,4.,8.]))
        self.encoder.layers[0] = nn.Linear(12,16)

    def forward(self,x):
        phase = x[...,2:3]*self.frequencies
        return super().forward(torch.cat((x,phase.sin(),phase.cos()),-1))


def load(filename):
    checkpoint = torch.load(filename,map_location='cpu',weights_only=True)
    model = HeightNet(checkpoint['task'],checkpoint['arch'])
    model.load_state_dict(checkpoint['model'])
    return model.eval()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('task',choices=('top','dual'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    trainset = base.split(args.folder,'train',args.task,'pointnet')
    val = base.split(args.folder,'val',args.task,'pointnet')
    # Reuse the exact loss, schedule, checkpoint selection and reload tests from both runs.
    with patch.object(base,'Perception',HeightNet):
        for seed in base.SEEDS:
            base.train(args.folder,args.task,'fourier',seed,trainset,val)
