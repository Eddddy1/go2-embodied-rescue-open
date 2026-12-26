# SPDX-License-Identifier: Apache-2.0
"""Separate predeclared longer-lookahead native teacher; independent heldout."""
import argparse,shutil
from pathlib import Path
import torch
from benchmark.fetch_assets import ROOT,ensure_assets
from training_public import terrain_dynamic_fall_v07 as d7
from training_public import terrain_learned_contact_brake_v12 as m
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["fit_data","train","generate_test","test"]);p.add_argument("--original-data",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--cache",type=Path,default=ROOT/".asset_cache");a=p.parse_args()
    torch.set_num_threads(1);cache=ensure_assets(a.cache)
    # Same training-only bank and action set; branches predict 240ms maximum
    # while live controller replans every 80ms. Fresh independent val/test.
    m.C.update({"lookahead":12,"seed":121001,"validation":list(range(121040,121048)),"test":list(range(121060,121072))})
    for k in ("train","dagger","validation","test"):d7.C["v12_"+k]=m.C[k]
    if a.mode=="fit_data":
        a.data.mkdir(parents=True,exist_ok=False)
        for k in ("v12_train","v12_dagger"):shutil.copytree(a.original_data/k,a.data/k)
        d7.generate(cache,a.data,("v12_validation",))
    elif a.mode=="train":a.output.mkdir(parents=True,exist_ok=False);m.train_data(cache,a.data,a.output)
    elif a.mode=="generate_test":d7.generate(cache,a.data,("v12_test",))
    else:m.test(cache,a.data,a.output)
if __name__=="__main__":main()
