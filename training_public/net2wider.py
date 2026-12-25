# SPDX-License-Identifier: Apache-2.0
"""Function-preserving channel widening for the archived RGB encoder.

Implements Net2WiderNet duplication/division initialization; the widened
network can then be optimized using training data. Does not claim improved
policy capability or reproduce the original paper benchmark.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from sim.v12.support_perception import SupportPerception
from sim.v12.expanded_navigation_features import ExpandedRGBEncoder

def widen(source,channels=(64,128,256)):
    dest=ExpandedRGBEncoder(channels,training_channel_dropout=0.).to(dtype=source[0].weight.dtype).eval()
    old=[source[i].out_channels for i in (0,2,4)]
    ids=[torch.arange(new)%prev for new,prev in zip(channels,old)]
    counts=[torch.bincount(ix,minlength=c) for ix,c in zip(ids,old)]
    with torch.no_grad():
        for k,idx in enumerate((0,2,4)):
            orig=source[idx];layer=dest[idx];out=ids[k]
            if k==0:
                layer.weight.copy_(orig.weight[out])
            else:
                inn=ids[k-1];div=counts[k-1][inn].reshape(1,-1,1,1)
                layer.weight.copy_(orig.weight[out][:,inn]/div)
            layer.bias.copy_(orig.bias[out])
        last=ids[-1];dense_indices=(last[:,None]*16+torch.arange(16)[None]).flatten()
        multiplicity=counts[-1][last].repeat_interleave(16)
        dest[8].weight.copy_(source[8].weight[:,dense_indices]/multiplicity)
        dest[8].bias.copy_(source[8].bias)
    return dest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--channels",nargs=3,type=int,default=[64,128,256])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(42)
    original=SupportPerception().eval()
    original.load_state_dict(torch.load(a.encoder,map_location="cpu",weights_only=True)["model"])
    if any(n<old for n,old in zip(a.channels,(12,24,32))):p.error("channel counts must not shrink")
    expanded=widen(original.image,tuple(a.channels))
    probes=torch.rand(16,3,64,64)
    with torch.no_grad():error=float((original.image(probes)-expanded(probes)).abs().max())
    # Independent float64 check distinguishes algebraic preservation from FP32 accumulation.
    original64=copy.deepcopy(original.image).double().eval();expanded64=widen(original64,tuple(a.channels))
    with torch.no_grad():error64=float((original64(probes.double())-expanded64(probes.double())).abs().max())
    if error64>1e-10 or error>1e-4:raise AssertionError(f"widening parity failed: FP32={error}, FP64={error64}")
    np.savez_compressed(a.output/"encoder_weights.npz",**{"image."+k:v.detach().numpy() for k,v in expanded.state_dict().items()})
    r={"scope":"function preserving initialization parity on seeded synthetic probes, no training improvement claim",
       "old_channels":[12,24,32],"new_channels":a.channels,"probes":16,"max_abs_error_fp32":error,"max_abs_error_fp64":error64,"precision_thresholds":{"fp32":1e-4,"fp64":1e-10},
       "old_parameters":sum(x.numel() for x in original.image.parameters()),"new_parameters":sum(x.numel() for x in expanded.parameters())}
    (a.output/"report.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r,indent=2))
if __name__=="__main__":main()
