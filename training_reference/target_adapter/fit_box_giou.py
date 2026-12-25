# SPDX-License-Identifier: Apache-2.0
"""One fixed164-parameter box-readout fit, final-v12 Native+PBR domains."""
from pathlib import Path
import argparse,json,hashlib,time,copy
import numpy as np,torch,onnx
from torch.nn import functional as F
from sim.v9.train_football_detector import DenseFootballDetector,train_loss
from sim.v12.train_pbr_football import score_predictions

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def giou_loss(p,t):
 inter=(torch.minimum(p[:,2:],t[:,2:])-torch.maximum(p[:,:2],t[:,:2])).clamp(min=0).prod(1)
 union=(p[:,2:]-p[:,:2]).clamp(min=0).prod(1)+(t[:,2:]-t[:,:2]).clamp(min=0).prod(1)-inter
 enclosure=(torch.maximum(p[:,2:],t[:,2:])-torch.minimum(p[:,:2],t[:,:2])).clamp(min=0).prod(1).clamp(min=1e-9)
 return 1-inter/union.clamp(min=1e-9)+(enclosure-union)/enclosure

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--initialize',type=Path,required=True);p.add_argument('--contract',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.manual_seed(112859);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 device='cuda';data={}
 for s in ['train','validation']:
  with np.load(a.data/(s+'.npz')) as f:data[s]={k:torch.from_numpy(f[k].copy()).to(device) for k in ['rgb','target','boxes_evaluator_only','domain']}
 model=DenseFootballDetector().to(device);initial=torch.load(a.initialize,map_location=device,weights_only=True);model.load_state_dict(initial);model.requires_grad_(False);model.box_heads.requires_grad_(True);frozen={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('box_heads.')};assert sum(v.numel() for v in model.parameters() if v.requires_grad)==164
 opt=torch.optim.AdamW(model.box_heads.parameters(),lr=2e-4,weight_decay=.0004);train=data['train'];val=data['validation'];domain_ids=[];history=[];best=None;best_rank=None;best_step=0;baseline_metrics=None;started=time.monotonic()
 with torch.no_grad():
  source_pred=torch.cat([model(x) for x in train['rgb'].split(128)])
  a_box=source_pred[:,None,1:];truth=train['boxes_evaluator_only'];t_box=truth[:,:,1:];inter=(torch.minimum(a_box[:,:,2:],t_box[:,:,2:])-torch.maximum(a_box[:,:,:2],t_box[:,:,:2])).clamp(min=0).prod(2);union=(a_box[:,:,2:]-a_box[:,:,:2]).clamp(min=0).prod(2)+(t_box[:,:,2:]-t_box[:,:,:2]).clamp(min=0).prod(2)-inter;overlaps=inter/union.clamp(min=1e-9)*(truth[:,:,0]>.5);best_iou,match=overlaps.max(1)
  train['target']=truth[torch.arange(len(truth),device=device),match].clone()
  eligible=(source_pred[:,0]>=.5)&(best_iou>=.1)&(train['target'][:,0]>.5)
  domain_ids=[torch.where((train['domain']==k)&eligible)[0] for k in range(2)]
  if not all(len(d)>0 for d in domain_ids):raise ValueError('no recognized positive proposals in a training domain')
 cfg={'status':'REGISTERED_BEFORE_FIRST_UPDATE','seed':112859,'steps':600,'batch':64,'optimizer':'AdamW','learning_rate':2e-4,'weight_decay':.0004,'decay_at':400,'clip_gradient_norm':2.,'precision':'FP32 TF32off','trainable_parameters':164,'sampling':'32Native+32PBR recognized-positive proposal calibration, initialconf>=.5/bestIoU>=.1 only; rawfull evaluations unchanged','calibration_pool_counts':[len(v) for v in domain_ids],'target_assignment':'closest true visible box by frozen baseline proposal IoU, offline only; no largest-object conflict','augmentation':'none; original float32 pixels unchanged','loss':'existing dense box+decoded relative L1 loss plus1.0 visible selected-box GIoU','selection':'maximize min Native val frameP/R subject PBR val matched frames>=its frozen baseline, tie NativeTP thenPBRTP; eval seeds excluded','initialize_sha256':sha(a.initialize),'data_sha256':{s:sha(a.data/(s+'.npz')) for s in data},'script_sha256':sha(Path(__file__))};(a.output/'configuration.json').write_text(json.dumps(cfg,indent=2)+'\n')
 @torch.no_grad()
 def validate(step,loss):
  nonlocal baseline_metrics,best,best_rank,best_step
  model.eval();pred=torch.cat([model(x) for x in val['rgb'].split(128)]).cpu().numpy();truth=val['boxes_evaluator_only'].cpu().numpy();dom=val['domain'].cpu().numpy();metrics=[score_predictions(pred[dom==k],truth[dom==k]) for k in range(2)]
  if baseline_metrics is None:baseline_metrics=copy.deepcopy(metrics)
  eligible=metrics[1]['tp_frames']>=baseline_metrics[1]['tp_frames'];rank=(min(metrics[0]['precision'],metrics[0]['recall']),metrics[0]['tp_frames'],metrics[1]['tp_frames'])
  state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};torch.save(state,a.output/f'step_{step:04}.pt')
  if eligible and (best_rank is None or rank>best_rank):best_rank=rank;best=copy.deepcopy(state);best_step=step
  row={'step':step,'loss':loss,'seconds':time.monotonic()-started,'native_val':metrics[0],'pbr_val':metrics[1],'pbr_nonregression_eligible':eligible};history.append(row);print(json.dumps(row),flush=True)
 validate(0,None)
 for step in range(1,601):
  model.train();ids=torch.cat([d[torch.randint(len(d),(32,),device=device)] for d in domain_ids]);rgb=train['rgb'][ids];target=train['target'][ids];pred=model(rgb);visible=target[:,0]>.5
  loss=train_loss(model,rgb,target,decode_boxes=True,hard_max_weight=.15,relative_box_weight=.1)
  geometry=giou_loss(pred[visible,1:],target[visible,1:]).mean() if visible.any() else loss*0
  loss=loss+geometry;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.box_heads.parameters(),2.);opt.step()
  if step==400:opt.param_groups[0]['lr']=1e-4
  if step%100==0:validate(step,float(loss.detach()))
 assert best is not None;model.load_state_dict(best);exact=all(torch.equal(v.detach().cpu(),frozen[k]) for k,v in model.state_dict().items() if k in frozen);assert exact
 model.cpu().eval();torch.save(best,a.output/'detector.pt');path=a.output/'detector.onnx';torch.onnx.export(model,torch.zeros(1,3,64,64),path,input_names=['obs'],output_names=['actions'],dynamic_axes={'obs':{0:'batch'},'actions':{0:'batch'}},opset_version=17,dynamo=False)
 g=onnx.load(path);onnx.helper.set_model_props(g,{'go2_contract':json.dumps(json.loads(a.contract.read_text()),separators=(',',':')),'status':'v12NativePBR164boxHeadGIoU candidate, not accepted','trainable_parameters':'164'});onnx.save(g,path)
 from sim.v9.export_corridor_agent import promote_tensor_constants
 promote_tensor_constants(path)
 x=val['rgb'][::max(1,len(val['rgb'])//80)].cpu().numpy()
 with torch.no_grad():y=model(torch.from_numpy(x)).numpy()
 np.savez_compressed(a.output/'source_numeric_fixtures.npz',rgb=x,actions=y)
 result={**cfg,'status':'FIT_FINISHED_REQUIRES_CPU_AND_FULL_PROTOCOL_EVAL','selected_step':best_step,'frozen_CNN_center_and_buffers_exact':exact,'history':history,'seconds':time.monotonic()-started,'onnx_sha256':sha(path)};(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print({'selected_step':best_step,'seconds':result['seconds'],'sha':result['onnx_sha256']},flush=True)
if __name__=='__main__':main()
