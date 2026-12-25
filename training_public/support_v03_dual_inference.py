# SPDX-License-Identifier: Apache-2.0
"""Fusion and inference for the dual-view research sensor contract."""
from training_public.support_v03_dual import fuse
from training_public.support_v03_inference import classify,load_weights

def classify_dual(loaded,views,lidar,reference,gate,threshold):
    """views shape [2,B,3,18,9,2]; both views height relative to the same
    measured reference and ray validity, plus horizontal lidar and reference.
    """
    if views.ndim!=6 or views.shape[0]!=2:raise ValueError("expected dual views")
    return classify(loaded,fuse(views),lidar,reference,gate,threshold)
