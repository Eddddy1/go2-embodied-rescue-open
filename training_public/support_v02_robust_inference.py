# SPDX-License-Identifier: Apache-2.0
"""Strict robust checkpoint wrapper, sensor-only inference and fixed abstention."""
import numpy as np
from training_public.support_v02_robust import load_weights,robust_features,probabilities

def classify(loaded,depth,lidar,reference,threshold):
    if not (.5<=threshold<=1.01):raise ValueError("invalid threshold")
    model,mean,std=loaded
    x=robust_features(depth,lidar,reference)
    if not np.isfinite(x).all():raise ValueError("invalid sensor data")
    p=probabilities(model,x,mean,std)
    raw=p.argmax(-1)
    return np.where(p[...,1]>=threshold,1,np.where(raw==0,0,2)),p
