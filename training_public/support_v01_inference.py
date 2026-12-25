# SPDX-License-Identifier: Apache-2.0
"""Load project-generated NPZ weights without pickle; calibrated abstention."""
from pathlib import Path
import numpy as np
import torch
from sim.v12.support_perception import SupportPerception

def load_support(weights: Path):
    model=SupportPerception()
    with np.load(weights,allow_pickle=False) as z:
        expected=model.state_dict()
        if set(z.files)!=set(expected):raise ValueError("unexpected weight keys")
        tensors={}
        for name, ref in expected.items():
            a=z[name]
            if a.shape!=tuple(ref.shape) or a.dtype!=ref.numpy().dtype or not np.all(np.isfinite(a)):
                raise ValueError("invalid tensor "+name)
            tensors[name]=torch.from_numpy(a.copy())
        model.load_state_dict(tensors,strict=True)
    return model.eval()

@torch.no_grad()
def classify(model,obs,rgb,threshold):
    """obs [B,189] meters/validity/gravity; rgb [B,3,64,64] float in [0,1]."""
    p=model(obs,rgb).reshape(-1,3,3).softmax(-1)
    safe=p[:,:,1]>=threshold
    raw=p.argmax(-1)
    result=torch.where(safe,1,torch.where(raw==0,0,2))
    return result,p
