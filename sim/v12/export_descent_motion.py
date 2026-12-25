# SPDX-License-Identifier: Apache-2.0
"""Compose a trained small descent residual with the frozen motion skill.

The command-override input is for offline feasibility only, not submission.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper,numpy_helper
import torch

from sim.v9.compact_onnx import compact_affine_graph


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False);s=saved['actor_state_dict']
    model=onnx.load(a.source);g=model.graph;v={i.name:numpy_helper.to_array(i) for i in g.initializer}
    for i in (0,2,4,6):
        for kind in ('weight','bias'):
            if not np.array_equal(s[f'mlp.base.{i}.{kind}'].numpy(),v[f'controller.motion.actor.{i}.{kind}']):
                raise ValueError('frozen source actor mismatch')
    last=[n for n in g.node if n.op_type=='Gemm' and n.input[1]=='controller.motion.actor.6.weight']
    if len(last)!=1:raise ValueError('hidden feature hook missing')
    hidden=last[0].input[0]
    actions=[n for n in g.node if 'actions' in n.output]
    if len(actions)!=1:raise ValueError('actions output hook changed')
    actions[0].output[0]='descent/base_actions'
    for n in g.node:
        for i,name in enumerate(n.input):
            if name=='/Concat_output_0':n.input[i]='command_override'
    g.input.append(helper.make_tensor_value_info('command_override',onnx.TensorProto.FLOAT,['batch',3]))
    pitch=np.zeros((189,1),np.float32);pitch[3]=1
    arrays={'descent/weight':s['mlp.residual.weight'].numpy().T,'descent/bias':s['mlp.residual.bias'].numpy(),
            'descent/pitch':pitch,'descent/offset':np.array(.04,np.float32),'descent/width':np.array(.08,np.float32),
            'descent/amplitude':np.array(.4,np.float32),'descent/zero':np.array(0,np.float32),
            'descent/one':np.array(1,np.float32),'descent/negative_one':np.array(-1,np.float32)}
    g.initializer.extend(numpy_helper.from_array(x,name) for name,x in arrays.items())
    g.node.extend([helper.make_node('MatMul',[hidden,'descent/weight'],['descent/h']),
      helper.make_node('Add',['descent/h','descent/bias'],['descent/logit']),
      helper.make_node('Tanh',['descent/logit'],['descent/unit']),
      helper.make_node('MatMul',['obs','descent/pitch'],['descent/observed_pitch']),
      helper.make_node('Sub',['descent/observed_pitch','descent/offset'],['descent/shift']),
      helper.make_node('Div',['descent/shift','descent/width'],['descent/fraction']),
      helper.make_node('Clip',['descent/fraction','descent/zero','descent/one'],['descent/gate']),
      helper.make_node('Mul',['descent/unit','descent/amplitude'],['descent/correction']),
      helper.make_node('Mul',['descent/correction','descent/gate'],['descent/gated']),
      helper.make_node('Add',['descent/base_actions','descent/gated'],['descent/combined']),
      helper.make_node('Clip',['descent/combined','descent/negative_one','descent/one'],['actions'])])
    helper.set_model_props(model,{'diagnostic_status':'BOUNDED_DESCENT_COMMAND_SKILL_NOT_AGENT'})
    onnx.checker.check_model(model)
    result=compact_affine_graph(model,pack_elementwise=True,shared_projections=True,normalize_clips=True,combine_projections=True)
    onnx.checker.check_model(result);a.output.parent.mkdir(parents=True,exist_ok=True);onnx.save(result,a.output)
    report={'status':'TEACHER_COMMAND_MOTION_NOT_AGENT','model':str(a.output.resolve()),
            'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'nodes':len(result.graph.node),
            'checkpoint':str(a.checkpoint.resolve()),'iteration':saved['iteration'],'frozen_actor_matched':True}
    a.output.with_suffix('.manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
