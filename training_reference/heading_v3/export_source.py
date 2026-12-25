# SPDX-License-Identifier: Apache-2.0
"""Compose legal-observation recurrent navigation and the frozen motion skill."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper,numpy_helper,compose
import torch

from sim.v9.compact_onnx import compact_affine_graph
from sim.v12.navigation_gru import FrozenNavFeatures,NavSequence,NavStep


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--motion',type=Path,required=True)
    p.add_argument('--encoder',type=Path,required=True);p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--heading-feedback',action='store_true',help='relative IMU heading with reference-vector policy')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if a.heading_feedback:
        from sim.v12.heading_navigation import HeadingNavSequence,HeadingNavStep
        network=HeadingNavSequence();step_type=HeadingNavStep
    else:network=NavSequence();step_type=NavStep
    network.load_state_dict(saved['model'])
    step=step_type(FrozenNavFeatures(a.encoder),network).eval();torch.set_num_threads(1)
    names=('obs','rgb','state','sensor_meta','command','nav_state','episode_start','episode_end')
    with tempfile.TemporaryDirectory(prefix='go2-nav-gru-') as folder:
        path=Path(folder)/'step.onnx'
        torch.onnx.export(step,(torch.zeros(1,189),torch.zeros(1,3,64,64),torch.zeros(1,32),torch.zeros(1,8)),path,
                          input_names=list(names[:4]),output_names=list(names[4:]),
                          dynamic_axes={name:{0:'batch'} for name in names},opset_version=17,dynamo=False)
        overlay=compose.add_prefix(onnx.load(path),'navigation/')
    # The foundation has already been compacted. Give its generated packed
    # tensor names a separate namespace before the combined graph is folded.
    model=compose.add_prefix(onnx.load(a.motion),'body/');g=model.graph
    aliases_body={f'body/{name}':name for name in ('obs','rgb','state','sensor_meta','command_override','actions','next_state')}
    for node in g.node:
        for i,name in enumerate(node.input):node.input[i]=aliases_body.get(name,name)
        for i,name in enumerate(node.output):node.output[i]=aliases_body.get(name,name)
    for value in list(g.input)+list(g.output)+list(g.value_info):value.name=aliases_body.get(value.name,value.name)
    if [v.name for v in g.input]!=['obs','rgb','state','sensor_meta','command_override']:
        raise ValueError('expected frozen command-override motion foundation')
    keep=[v for v in g.input if v.name!='command_override'];del g.input[:];g.input.extend(keep)
    for node in g.node:
        for i,name in enumerate(node.input):
            if name=='command_override':node.input[i]='navigation/command'
    state_producers=[n for n in g.node if 'next_state' in n.output]
    if len(state_producers)!=1:raise ValueError('body state output changed')
    state_producers[0].output[0]='navigation/body_memory'
    aliases={f'navigation/{name}':name for name in names[:4]}
    for node in overlay.graph.node:
        for i,name in enumerate(node.input):node.input[i]=aliases.get(name,name)
    mask=np.zeros((1,32),np.float32);mask[:,:4]=1
    g.initializer.extend(overlay.graph.initializer)
    g.initializer.append(numpy_helper.from_array(mask,'navigation/body_keep'))
    body=list(g.node);del g.node[:];g.node.extend(list(overlay.graph.node)+body)
    g.node.extend([helper.make_node('Mul',['navigation/body_memory','navigation/body_keep'],['navigation/kept_body']),
                  helper.make_node('Add',['navigation/kept_body','navigation/nav_state'],['next_state']),
                  helper.make_node('Identity',['navigation/episode_start'],['episode_start']),
                  helper.make_node('Identity',['navigation/episode_end'],['episode_end'])])
    g.output.extend([helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,['batch',1]) for name in names[-2:]])
    contract=json.loads(a.contract.read_text())
    if contract['id']!='go2-agent-v2':raise ValueError('v2 contract required')
    helper.set_model_props(model,{'go2_contract':json.dumps(contract,separators=(',',':')),
                                  'development_status':'LEGAL_INPUT_AGENT_REQUIRES_CLOSED_LOOP_ACCEPTANCE'})
    onnx.checker.check_model(model)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,a.output.with_suffix('.raw.onnx'))
    result=compact_affine_graph(model,pack_elementwise=True,shared_projections=True,normalize_clips=True,combine_projections=True)
    onnx.checker.check_model(result);a.output.parent.mkdir(parents=True,exist_ok=True);onnx.save(result,a.output)
    report={'status':'LEGAL_INPUT_DEVELOPMENT_AGENT_NOT_YET_ACCEPTED','model':str(a.output.resolve()),
            'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'nodes':len(result.graph.node),
            'checkpoint':str(a.checkpoint.resolve()),'training_update':saved['update'],
            'sources':{name:{'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
                       for name,path in (('motion',a.motion),('encoder',a.encoder),('contract',a.contract))},
            'state_slots':{'gait':[0,1,2,3],'nav_history':list(range(4,28)),'goal_confirmation':28,
                           'end_latch':29,'reserved':30,'start_latch':31},
            'runtime_inputs':'only obs/RGB/state/sensor_meta; no teacher map, stage label, seed or world pose'}
    if a.heading_feedback:
        report['state_slots'].update(goal_confirmation_and_latch=28,relative_heading_cos=29,relative_heading_sin=30)
        for name in ('goal_confirmation','end_latch','reserved'):report['state_slots'].pop(name,None)
    a.output.with_suffix('.manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
