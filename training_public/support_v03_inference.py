# SPDX-License-Identifier: Apache-2.0
"""Strict loading and fixed calibrated geometry abstention, sensor arrays only."""
import numpy as np
from training_public.support_v03 import load_weights,features,gate_stats,gate_mask,gated_probs,predict,GATES

def classify(loaded,depth,lidar,reference,gate,threshold):
    if gate not in GATES or not (.5<=threshold<=1.01):raise ValueError("unsupported gate or threshold")
    model,mean,std=loaded;z={"depth":depth,"lidar":lidar,"reference":reference}
    x=features(z);gs=gate_stats(z)
    if not np.isfinite(x).all() or not np.isfinite(gs).all():raise ValueError("invalid sensor values")
    p=predict(model,x,mean,std);pp=gated_probs(p,gs,gate);raw=pp.argmax(-1)
    pred=np.where(pp[...,1]>=threshold,1,np.where(raw==0,0,2))
    return pred,p,gate_mask(gs,gate)
