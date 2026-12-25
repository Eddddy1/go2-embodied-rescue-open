# SPDX-License-Identifier: Apache-2.0
"""Prepare final-v12 Native/PBR domain-balanced box-head development data."""
from pathlib import Path
import argparse,json,hashlib,numpy as np

def digest(x):return hashlib.sha256(x.tobytes()).digest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--native-train',type=Path,required=True);p.add_argument('--native-val',type=Path,required=True);p.add_argument('--pbr-data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 data={};stats={};train_hash=set()
 for split,nat in [('train',a.native_train),('validation',a.native_val)]:
  report=json.load(open(nat/'summary.json'));assert report['task']=='public-football-detection' and report['version']=='2';assert report['seeds']==([1101,1102] if split=='train' else [2101,2102])
  pools={0:[],1:[]};unobservable=0
  for ep in report['episode_records']:
   path=nat/f"seed{ep['seed']}_episode{ep['episode']:02d}.npz"
   with np.load(path) as f:x=f['rgb'];b=f['visible_box'];visible=f['rgb64_mask_signal']
   for i,(im,box,sig) in enumerate(zip(x,b,visible)):
    if box[0]>.5 and not sig:unobservable+=1;continue
    truth=np.zeros((2,5),np.float32);truth[0]=box;pools[0].append((im.copy(),box.copy(),truth))
  with np.load(a.pbr_data/(split+'.npz')) as f:
   for x,y,b in zip(f['rgb'],f['target'],f['boxes_evaluator_only']):pools[1].append((x.copy(),y.copy(),b.copy()))
  rows=[];seen=set();excluded=0
  for domain in (0,1):
   kept=0
   for x,y,b in pools[domain]:
    key=digest(x)
    if key in seen or (split=='validation' and key in train_hash):excluded+=1;continue
    seen.add(key);rows.append((x,y,b,domain));kept+=1
   stats[split+'_domain'+str(domain)]={'raw':len(pools[domain]),'kept':kept}
  if split=='train':train_hash=seen
  rgb=np.stack([r[0] for r in rows]).astype(np.float32);target=np.stack([r[1] for r in rows]);boxes=np.stack([r[2] for r in rows]);domain=np.array([r[3] for r in rows],np.uint8)
  assert np.isfinite(rgb).all() and rgb.min()>=0 and rgb.max()<=1
  np.savez_compressed(a.output/(split+'.npz'),rgb=rgb,target=target,boxes_evaluator_only=boxes,domain=domain)
  stats[split]={'frames':len(rows),'exact_pixel_duplicate_exclusions':excluded,'native_unobservable_positive_training_exclusions':unobservable}
 result={'scope':'development subset only: actual official-v12 Native training/val seeds plus original-authored-PBR course development frames; no eval seeds in fit','domain0':'public-football-detection@2 Native MuJoCo3.17','domain1':'public-course-agent@1-lifecycle-football-contact-pbr original Worker2250… sceneffb2…','data_pixels_unchanged':True,'dedup':'exact RGB32 tensor SHA, exclude val hashes already in train and within split duplicates; raw complete validation/eval protocols retained separately','training_label_policy':'native invisible-to-RGB64 positive examples excluded as unobservable training ambiguity; raw GT and full evaluations unchanged','sources':{'native_training':str(a.native_train.resolve()),'native_validation':str(a.native_val.resolve()),'pbr':str(a.pbr_data.resolve())},'stats':stats}
 (a.output/'registration.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
