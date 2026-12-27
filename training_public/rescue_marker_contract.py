# SPDX-License-Identifier: Apache-2.0
"""Public virtual optical contract shared by scene generation and RGB inference.
No simulator state, truth, target location or scene metadata.
"""
import hashlib,math
import cv2
import numpy as np
W,H=320,240
FOV=60.
SIDE=.24
TARGET_ID=7
FRAMES=3
def dictionary():return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def intrinsics(width=W,height=H):
    f=H/(2*math.tan(math.radians(FOV)/2))
    return np.array([[f*width/W,0,(W/2)*(width/W)-.5],
                     [0,f*height/H,(H/2)*(height/H)-.5],[0,0,1]],np.float64)
