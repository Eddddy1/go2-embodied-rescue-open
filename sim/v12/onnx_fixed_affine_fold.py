# SPDX-License-Identifier: Apache-2.0
"""Fold fixed affine arithmetic only; never alter learned MoE/CNN tensors.

This algebraic transformation can change FP32 rounding. Source-vs-ORT
arithmetic must be checked separately; no neural pruning or precision change.
"""
import copy
import numpy as np
import onnx
from onnx import helper,numpy_helper


def fold_fixed_affines(proto):
    model=copy.deepcopy(proto);arrays={t.name:numpy_helper.to_array(t).copy() for t in model.graph.initializer}
    nodes=list(model.graph.node);used={};public={v.name for v in model.graph.output}
    for i,n in enumerate(nodes):
        for x in n.input:used.setdefault(x,[]).append(i)
    protected=lambda name: ((name.startswith('motion.core.') and not name.startswith(('motion.core.norm.','motion.core.softmax.')))
                            or name.startswith(('image.','motion.history_decoder.')) or 'history_decoder' in name)
    skip=set();new=[];records=[];serial=0
    def tensor(value):
        nonlocal serial
        name=f'fixed_affine_fold_{serial}';serial+=1
        value=np.asarray(value,dtype=np.float32);arrays[name]=value;model.graph.initializer.append(numpy_helper.from_array(value,name));return name
    for i,node in enumerate(nodes):
        if i in skip:continue
        if node.op_type not in ('MatMul','Gemm') or len(node.output)!=1 or len(node.input)<2 or node.input[1] not in arrays or protected(node.input[1]):new.append(node);continue
        attrs={a.name:helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get('transA',0):new.append(node);continue
        W=arrays[node.input[1]]
        if W.ndim!=2:new.append(node);continue
        W=W.T if attrs.get('transB',0) else W
        W=W*attrs.get('alpha',1.)
        bias=np.zeros(W.shape[1],np.float32)
        if len(node.input)>2:
            if node.input[2] not in arrays or protected(node.input[2]):new.append(node);continue
            try:bias=np.broadcast_to(arrays[node.input[2]],(1,W.shape[1])).reshape(-1).copy()*attrs.get('beta',1.)
            except ValueError:new.append(node);continue
        output=node.output[0];folded=[];input_name=node.input[0]
        while output not in public and len(used.get(output,[]))==1:
            j=used[output][0];n=nodes[j]
            if n.op_type not in ('Add','Sub','Mul','Div') or len(n.input)!=2:break
            k=0 if n.input[1]==output else 1
            const=n.input[k]
            if const not in arrays:break
            try:v=np.broadcast_to(arrays[const],(1,W.shape[1])).reshape(-1)
            except ValueError:break
            if n.op_type=='Add':bias=bias+v
            elif n.op_type=='Sub':
                if k==0:W=-W;bias=v-bias
                else:bias=bias-v
            elif n.op_type=='Mul':W=W*v[None];bias=bias*v
            elif n.op_type=='Div':
                if k==0 or np.any(v==0):break
                W=W/v[None];bias=bias/v
            folded.append(j);output=n.output[0]
        # Fold a scalar input scale into this fixed matrix as well.
        producer={n.output[0]:j for j,n in enumerate(new) if len(n.output)==1}
        before=None
        if input_name in producer:
            j=producer[input_name];p=new[j]
            if p.op_type in ('Mul','Div') and len(used.get(input_name,[]))==1:
                if p.input[1] in arrays and arrays[p.input[1]].size==1:
                    v=float(arrays[p.input[1]].reshape(-1)[0]);v=(1/v if p.op_type=='Div' and v else v)
                    if np.isfinite(v) and v!=0:W=W*v;input_name=p.input[0];before=p
        if not folded and before is None:new.append(node);continue
        if before is not None:new.remove(before)
        skip.update(folded)
        result=helper.make_node('Gemm',[input_name,tensor(W),tensor(bias)],[output],name=node.name+'_fixed_affine',transB=0)
        new.append(result);records.append({'node':node.name,'following_nodes':len(folded),'input_scale':before is not None})
    del model.graph.node[:];model.graph.node.extend(new)
    required={x for n in model.graph.node for x in n.input}
    init=[t for t in model.graph.initializer if t.name in required]
    del model.graph.initializer[:];model.graph.initializer.extend(init)
    onnx.checker.check_model(model)
    return model,records


def fold_scalar_and_sums(proto):
    """Known 2D sum reductions/scalar affine chains; preserve all NN weights."""
    model=copy.deepcopy(proto);model=onnx.shape_inference.infer_shapes(model,strict_mode=True)
    shapes={v.name:[x.dim_value if x.HasField('dim_value') else None for x in v.type.tensor_type.shape.dim]
            for v in [*model.graph.input,*model.graph.value_info,*model.graph.output]}
    arrays={t.name:numpy_helper.to_array(t) for t in model.graph.initializer}
    uses={};nodes=list(model.graph.node);public={v.name for v in model.graph.output}
    for i,n in enumerate(nodes):
        for x in n.input:uses.setdefault(x,[]).append(i)
    skip=set();out=[];records=[];serial=0
    def tensor(v):
        nonlocal serial
        name=f'scalar_sum_fold_{serial}';serial+=1;model.graph.initializer.append(numpy_helper.from_array(np.asarray(v,np.float32),name));return name
    for i,n in enumerate(nodes):
        if i in skip:continue
        if n.output[0] in public or len(uses.get(n.output[0],[]))!=1:out.append(n);continue
        j=uses[n.output[0]][0];following=nodes[j]
        shape=shapes.get(n.input[0],[])
        attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type=='ReduceMean' and len(shape)==2 and shape[1] in (8,32) and attrs.get('axes')==[1] and attrs.get('keepdims',1)==1 and following.op_type=='Mul':
            other=following.input[1] if following.input[0]==n.output[0] else following.input[0]
            if other in arrays and arrays[other].size==1 and float(arrays[other])==shape[1]:
                out.append(helper.make_node('MatMul',[n.input[0],tensor(np.ones((shape[1],1)))],list(following.output),name=n.name+'_sum'))
                skip.add(j);records.append({'sum':n.name});continue
        if n.op_type=='Sub' and len(shape)==2 and shape[1]==1 and n.input[1] in arrays and arrays[n.input[1]].size==1 and following.op_type=='Div' and following.input[0]==n.output[0] and following.input[1] in arrays and arrays[following.input[1]].size==1:
            numerator=float(arrays[n.input[1]].reshape(-1)[0]);den=float(arrays[following.input[1]].reshape(-1)[0])
            out.append(helper.make_node('Gemm',[n.input[0],tensor([[1/den]]),tensor([-numerator/den])],list(following.output),name=n.name+'_scalar_affine'))
            skip.add(j);records.append({'scalar':n.name});continue
        out.append(n)
    del model.graph.node[:];model.graph.node.extend(out)
    required={x for n in model.graph.node for x in n.input};initializers=[t for t in model.graph.initializer if t.name in required]
    del model.graph.initializer[:];model.graph.initializer.extend(initializers)
    # Old inferred value_info may describe removed intermediates; recompute.
    del model.graph.value_info[:]
    onnx.checker.check_model(model);return model,records
