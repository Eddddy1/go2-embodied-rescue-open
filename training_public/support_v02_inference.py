# SPDX-License-Identifier: Apache-2.0
"""Strict no-pickle checkpoint loading and calibrated corridor abstention."""
from pathlib import Path
import numpy as np
import torch
from training_public.support_v02 import features,make_model_network,T,S

EXPECTED={"depth":2*len(T)*len(S)+7+3*len(T)+34+2,"lidar":36}

def load_support(weights:Path,method="depth"):
    if method not in EXPECTED:raise ValueError("invalid feature method")
    net=make_model_network(EXPECTED[method])
    expected=net.state_dict()
    with np.load(weights,allow_pickle=False) as z:
        if set(z.files)!=set(expected)|{"mean","std"}:raise ValueError("unexpected keys")
        mean=z["mean"];std=z["std"]
        if mean.shape!=(EXPECTED[method],) or std.shape!=mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
            raise ValueError("invalid normalizer")
        state={}
        for k,a in expected.items():
            b=z[k]
            if b.shape!=tuple(a.shape) or b.dtype!=a.numpy().dtype or not np.isfinite(b).all():raise ValueError("bad tensor "+k)
            state[k]=torch.from_numpy(b.copy())
        net.load_state_dict(state)
    return net.eval(),torch.from_numpy(mean.copy()),torch.from_numpy(std.copy())

@torch.no_grad()
def classify(loaded,depth,lidar,reference,threshold,method="depth"):
    """Sensor arrays: [B,3,18,9,2] height+valid, [B,72,2] range+valid, [B,2] ground ref+valid."""
    net,mean,std=loaded
    x=features(depth,lidar,reference,method)
    if not np.isfinite(x).all() or not (.5<=threshold<=1.01):
        raise ValueError("invalid sensor values or threshold")
    xt=(torch.from_numpy(x.reshape(-1,x.shape[-1]))-mean)/std
    p=net(xt).softmax(-1).reshape(len(x),3,3)
    raw=p.argmax(-1);pred=torch.where(p[:,:,1]>=threshold,1,torch.where(raw==0,0,2))
    return pred,p
