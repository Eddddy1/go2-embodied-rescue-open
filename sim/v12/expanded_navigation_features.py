# SPDX-License-Identifier: Apache-2.0
"""Wider navigation perception for final-v12 PBR training.

The source-sized locomotion reference stays separate. This module expands
the existing three RGB layers without reducing their spatial output or
changing the 64-value feature interface. Initialization preserves the old
function; that is a starting point, not evidence of improved task success.
"""
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ExpandedRGBEncoder(nn.Sequential):
    def __init__(self,channels=(64,128,256),training_channel_dropout=.05):
        c1,c2,c3=channels
        if c3*16>4096:raise ValueError('flattened dimension exceeds the public reference loader limit')
        super().__init__(nn.Conv2d(3,c1,5,stride=2,padding=2),nn.ReLU(),
                         nn.Conv2d(c1,c2,3,stride=2,padding=1),nn.ReLU(),
                         nn.Conv2d(c2,c3,3,stride=2,padding=1),nn.ReLU(),
                         nn.AvgPool2d(2),nn.Flatten(),nn.Linear(c3*16,64),nn.ReLU())
        self.training_channel_dropout=training_channel_dropout

    def forward(self,rgb):
        for index,layer in enumerate(self):
            rgb=layer(rgb)
            # Independent masks let duplicated initialization channels learn
            # different features. Inference exports contain no dropout.
            if self.training and self.training_channel_dropout and index in (1,3,5):
                rgb=F.dropout2d(rgb,p=self.training_channel_dropout,training=True)
        return rgb


class ExpandedNavFeatures(nn.Module):
    def __init__(self,initialization_npz:Path,*,channels=(64,128,256)):
        super().__init__();self.image=ExpandedRGBEncoder(channels)
        ids=list(range(6))+list(range(45,189))
        self.register_buffer('select',torch.eye(189)[:,ids].contiguous())
        with np.load(initialization_npz,allow_pickle=False) as source:
            weights={name.removeprefix('image.'):torch.from_numpy(source[name].copy()) for name in source.files}
        self.image.load_state_dict(weights,strict=True)
        self.image.requires_grad_(True)

    def forward(self,obs,rgb):return torch.cat((obs@self.select,self.image(rgb)),dim=1)


def check_final_pbr_data_receipt(data_receipt:dict,acceptance_file:Path):
    """Require recorded final-PBR provenance before using raw training data.

    This checks provenance fields, not whether a dataset's labels are right.
    Feature-only caches from the former frozen RGB network are insufficient
    to train the widened RGB layers.
    """
    acceptance=json.loads(acceptance_file.read_text())
    required={
        'renderer':'three-webgl-authored-pbr/1',
        'camera_worker_sha256':acceptance['pbr_assets']['camera-worker.mjs']['sha256'],
        'scene_sha256':acceptance['files']['scene']['sha256'],
        'sensors_sha256':acceptance['files']['sensors']['sha256'],
        'representation':'raw_rgb_64_chw',
    }
    errors={key:{'expected':value,'actual':data_receipt.get(key)} for key,value in required.items() if data_receipt.get(key)!=value}
    if errors:raise ValueError(f'final PBR dataset provenance mismatch: {errors}')
    return required
