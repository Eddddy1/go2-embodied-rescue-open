# SPDX-License-Identifier: Apache-2.0
"""Route-independent motor intents for an offline feasibility probe.

Only high-level commands are discretized. All continuous-joint full-MoE
weights/actions stay FP32; this is not neural-weight quantization. Runtime
route/seed/coordinates are absent from this module.
"""
import numpy as np


def encode_commands(command):
    c=np.asarray(command,np.float32);out=np.zeros(c.shape[:-1]+(6,),np.float32)
    reverse=c[...,0]<-.08;slow=(c[...,0]>.08)&(c[...,0]<.325);fast=c[...,0]>=.325
    out[...,0]=reverse|fast;out[...,1]=slow|fast
    out[...,2]=c[...,2]>.12;out[...,3]=c[...,2]<-.12
    out[...,4]=c[...,1]>.06;out[...,5]=c[...,1]<-.06
    return out


def decode_bits(bits):
    b=np.asarray(bits,np.float32);x=-.25*b[...,0]+.25*b[...,1]+.4*b[...,0]*b[...,1]
    return np.stack((x,.18*(b[...,4]-b[...,5]),.6*(b[...,2]-b[...,3])),axis=-1).astype(np.float32)


def primitive_command(command):return decode_bits(encode_commands(command))
