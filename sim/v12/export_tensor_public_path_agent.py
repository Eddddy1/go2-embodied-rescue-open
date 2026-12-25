# SPDX-License-Identifier: Apache-2.0
"""Export FIRST; physical/PBR experiments are not started by this program."""
from pathlib import Path
import argparse,hashlib,json,sys
import ast
import os
import numpy as np
import onnx
from onnx import helper
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from sim.v12.tensor_public_path_agent_v4 import TensorPublicPathAgent
from sim.v12.export_learned_reverse_gate import load_body,BASE,AGENT
from sim.v12.pure_gait_clock import PureGaitClock
from sim.v12.full_moe_allowed_core import AllowedSoftmax
from sim.v12.onnx_static_cse import share_identical_expressions
from sim.v12.onnx_fixed_affine_fold import fold_fixed_affines,fold_scalar_and_sums

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--constants',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    source_path=BASE/'full_moe_phase_actor_v6/full_moe_phase_policy.pt';image=BASE/'balanced_pbr_rgb_v2/encoder_weights.npz';decoder=BASE/'phase_history_linear_decoder_v1/decoder.npz';clock=BASE/'pure_gait_clock_v3/manifest.json'
    source=torch.jit.load(str(source_path),map_location='cpu').eval();cfg=json.loads(clock.read_text());R=np.array(cfg['rotation'],np.float32)
    body=load_body().Memory32MoEBody(source,np.load(decoder),PureGaitClock(R,np.array([R[1,0],R[0,0]],np.float32))).eval();body.core.softmax=AllowedSoftmax(packed=True)
    model=TensorPublicPathAgent(body,image,a.constants).eval()
    # Store the complete Torch source object for arithmetic comparison only.
    dummy=(torch.zeros(1,189),torch.zeros(1,3,64,64),torch.zeros(1,32),torch.tensor([[0,0,1,1,0,0,1,1]],dtype=torch.float32))
    dummy[0][0,5]=-1;dummy[0][0,45:117]=1;dummy[0][0,117:]=1
    names=['obs','rgb','state','sensor_meta','actions','next_state','episode_start','episode_end'];raw=a.output/'agent.raw.onnx'
    with torch.no_grad():torch.onnx.export(model,dummy,raw,input_names=names[:4],output_names=names[4:],dynamic_axes={n:{0:'batch'} for n in names},opset_version=17,dynamo=False)
    proto=onnx.load(raw);nodes=[]
    for n in proto.graph.node:
        if n.op_type=='Constant' and len(n.attribute)==1 and n.attribute[0].name=='value':
            t=onnx.TensorProto();t.CopyFrom(n.attribute[0].t);t.name=n.output[0];proto.graph.initializer.append(t)
        else:nodes.append(n)
    del proto.graph.node[:];proto.graph.node.extend(nodes)
    aliases={};kept=[];outputs={x.name for x in proto.graph.output}
    def resolve(x):
        while x in aliases:x=aliases[x]
        return x
    for n in proto.graph.node:
        if n.op_type=='Identity' and n.output[0] not in outputs:aliases[n.output[0]]=resolve(n.input[0])
        else:kept.append(n)
    for n in kept:
        for i,name in enumerate(n.input):n.input[i]=resolve(name)
    del proto.graph.node[:];proto.graph.node.extend(kept);proto,sharing=share_identical_expressions(proto)
    proto,affine_folds=fold_fixed_affines(proto)
    proto,sum_folds=fold_scalar_and_sums(proto)
    (a.output/'affine_folds.json').write_text(json.dumps(affine_folds,indent=2))
    (a.output/'sum_folds.json').write_text(json.dumps(sum_folds,indent=2))
    metadata={m.key:m.value for m in onnx.load(AGENT/'agent.onnx').metadata_props}
    helper.set_model_props(proto,{**metadata,'status':'SINGLE_GRAPH_NAVIGATION_CANDIDATE_NOT_ACCEPTED','global_search':'offline public Astar path prior, no onlineglobal Astar claimed','runtime':'fourinputs/state32,noexternalmemory,novelocityorposeGT','motion':'complete original1592212parameters frozen,history49to450 approximate'})
    onnx.checker.check_model(proto);onnx.save(proto,a.output/'agent.onnx')
    # The Torch export environment deliberately has no ORT; read the official
    # literal without importing its runtime-dependent module. CPU audit below
    # uses the actual official loader in the separate required ORT environment.
    tree=ast.parse((ROOT/'sim/v9/onnx_submission.py').read_text())
    ALLOWED_OPS=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ALLOWED_OPS' for t in n.targets))
    elements=sum(int(np.prod(t.dims)) for t in proto.graph.initializer)
    report={'status':'EXPORTED_UNTESTED' if len(proto.graph.node)<=256 and elements<=2000000 else 'EXPORT_BUDGET_FAILED_NO_PBR',
            'agent_sha256':sha(a.output/'agent.onnx'),'nodes':len(proto.graph.node),'constant_elements':elements,'unsupported_ops':sorted({n.op_type for n in proto.graph.node}-ALLOWED_OPS),
            'bytes':(a.output/'agent.onnx').stat().st_size,'sharing':sharing,'body_source_sha256':sha(source_path),'image_sha256':sha(image),'constants_sha256':sha(a.constants),
            'MoE_parameters_retained':1592212,'CNN_parameters_retained':225920,'optimizer_steps':0,'external_runtime_cache':False,'state32':True,'PBR_runs':0,
            'known_limitations':['global Astar only offline constants','new approximate bounded measurementmatcher not equivalent3Drayoptimizer','sampledrectangularguard not fullterrainmap','unprovenfirstpoint/full12/detection100']}
    (a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if report['unsupported_ops'] or report['status']=='EXPORT_BUDGET_FAILED_NO_PBR':return
    fixture=Path(os.environ.get('GO2_EXPORT_FIXTURE', ROOT/'artifacts/export_fixture.npz'))
    with np.load(fixture) as f:inputs={k:f[k].copy() for k in names[:4]}
    inputs['state'][:]=0
    expected={k:[] for k in names[4:]}
    with torch.no_grad():
        for i in range(len(inputs['obs'])):
            ys=model(*(torch.from_numpy(inputs[k][i:i+1]) for k in names[:4]))
            for k,v in zip(names[4:],ys):expected[k].append(v.numpy()[0])
    np.savez_compressed(a.output/'reference_cases.npz',**inputs,**{k:np.asarray(v) for k,v in expected.items()})

if __name__=='__main__':main()
