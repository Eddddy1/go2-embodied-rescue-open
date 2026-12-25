# SPDX-License-Identifier: Apache-2.0
"""Build an independent zero-gate805 candidate; never train or deploy it."""
from pathlib import Path
import argparse
import os
import copy
import hashlib
import importlib.util
import json
import sys
from datetime import datetime

import numpy as np
import onnx
from onnx import helper
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim.v12.learned_reverse_gate import ReverseGateNavigationSequence, ReverseGateHeadingAgent, reverse_command, _legacy
from sim.v12.full_moe_allowed_core import AllowedSoftmax
from sim.v12.pure_gait_clock import PureGaitClock
from sim.v12.onnx_static_cse import share_identical_expressions

BASE = Path(os.environ.get('GO2_MOE_ARTIFACTS', ROOT/'artifacts/moe'))
AGENT = BASE / 'full_source_heading_agent_v3'
RUN = Path(os.environ.get('GO2_NAV_RUN', ROOT/'artifacts/navigation-run'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_body():
    path = AGENT / 'export_full_moe_memory32_body.py'
    spec = importlib.util.spec_from_file_location('_go2_frozen805_body', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    source_path = BASE / 'full_moe_phase_actor_v6/full_moe_phase_policy.pt'
    nav_path = BASE / 'full_source_heading_navigation_v3/best.pt'
    image_path = BASE / 'balanced_pbr_rgb_v2/encoder_weights.npz'
    decoder_path = BASE / 'phase_history_linear_decoder_v1/decoder.npz'
    clock_path = BASE / 'pure_gait_clock_v3/manifest.json'
    source = torch.jit.load(str(source_path), map_location='cpu').eval()
    cfg = json.loads(clock_path.read_text())
    rotation = np.array(cfg['rotation'], np.float32)
    body = load_body().Memory32MoEBody(source, np.load(decoder_path), PureGaitClock(rotation, np.array([rotation[1,0], rotation[0,0]], np.float32))).eval()
    # Only static pairwise-maximum arithmetic changes. Legacy L2 is untouched.
    original_softmax = body.core.softmax
    body.core.softmax = AllowedSoftmax(packed=True)
    assert body.core.norm.profile == 'legacy'
    sequence = ReverseGateNavigationSequence.from_805_checkpoint(nav_path).eval()
    model = ReverseGateHeadingAgent(body, image_path, sequence).eval()
    legacy_checkpoint = torch.load(nav_path, map_location='cpu', weights_only=True)
    legacy_sequence = _legacy.DirectNavigationSequence(relative_heading=True)
    legacy_sequence.load_state_dict(legacy_checkpoint['model'])
    # No learned base parameter is changed. New selectors are fixed buffers.
    preserved = {k: bool(torch.equal(v, sequence.state_dict()[k])) for k, v in legacy_checkpoint['model'].items()}
    assert all(preserved.values())
    assert int(torch.count_nonzero(sequence.reverse_gate.weight)) == int(torch.count_nonzero(sequence.reverse_gate.bias)) == 0
    # White-box command and gradient smoke only: backward, never optimizer.step.
    smoke = []
    base_cmd = torch.tensor([[.225, .1, -.3]])
    for value in (0., .5, 1., -.1):
        logit = torch.tensor([[value]], requires_grad=True)
        cmd = reverse_command(base_cmd, logit, sequence.reverse_forward_weight, sequence.reverse_bias)
        cmd[0,0].backward()
        bce_logit = torch.tensor([value], requires_grad=True)
        F.binary_cross_entropy_with_logits(bce_logit, torch.ones_like(bce_logit)).backward()
        smoke.append({'logit': value, 'command': cmd.detach().tolist()[0], 'command_dvx_dlogit': logit.grad.item(), 'bce_reverse1_dlogit': bce_logit.grad.item()})
    sequence.zero_grad(set_to_none=True)
    grad_context = torch.linspace(-1, 1, 292)[None]
    bce = F.binary_cross_entropy_with_logits(sequence.reverse_gate(grad_context), torch.ones(1,1))
    bce.backward()
    gate_grad = {'weight_max_abs': float(sequence.reverse_gate.weight.grad.abs().max()), 'bias': sequence.reverse_gate.bias.grad.item(),
                 'parameters_still_zero_after_backward': int(torch.count_nonzero(sequence.reverse_gate.weight)) == int(torch.count_nonzero(sequence.reverse_gate.bias)) == 0,
                 'optimizer_steps': 0}
    sequence.zero_grad(set_to_none=True)
    files = sorted((RUN / 'frames').glob('*.npz'))
    chosen = [files[i] for i in np.linspace(0, len(files)-1, 305, dtype=int)]
    feed = {k: [] for k in ('obs', 'rgb', 'state', 'sensor_meta')}
    expected = {k: [] for k in ('actions', 'next_state', 'episode_start', 'episode_end')}
    source_vs_unpacked = {k: 0. for k in expected}
    with torch.no_grad():
        # Both complete source bodies share all theta. Only packed max differs.
        unpacked_body = copy.deepcopy(body)
        unpacked_body.core.softmax = original_softmax
        old_model = _legacy.FullSourceHeadingAgent(unpacked_body, image_path, legacy_sequence).eval()
        for path in chosen:
            with np.load(path, allow_pickle=False) as f:
                inputs = {k: f['meta' if k == 'sensor_meta' else k].copy()[None] for k in feed}
            a = model(*[torch.from_numpy(inputs[k]) for k in feed])
            b = old_model(*[torch.from_numpy(inputs[k]) for k in feed])
            for k in feed:
                feed[k].append(inputs[k][0])
            for k, v, old_v in zip(expected, a, b):
                expected[k].append(v.numpy()[0])
                source_vs_unpacked[k] = max(source_vs_unpacked[k], float((v-old_v).abs().max()))
    np.savez_compressed(out/'real305_cases.npz', **{k: np.stack(v) for k, v in {**feed, **expected}.items()})
    (out/'real305_sources.json').write_text(json.dumps([{'path': str(p), 'sha256': sha(p)} for p in chosen], indent=2)+'\n')
    torch.save({'model': sequence.state_dict(), 'configuration': {**legacy_checkpoint['configuration'], 'reverse_gate': 'clip_linear292_1', 'reverse_gate_init': 'zero',
        'packed_softmax': True, 'normalization_profile': 'legacy', 'no_training': True}, 'base_navigation_sha256': sha(nav_path), 'update': legacy_checkpoint['update']}, out/'zero_gate_navigation.pt')
    names = ['obs','rgb','state','sensor_meta','actions','next_state','episode_start','episode_end']
    raw = out/'agent.raw.onnx'
    torch.onnx.export(model, tuple(torch.from_numpy(feed[k][0][None]) for k in feed), raw,
        input_names=names[:4], output_names=names[4:], dynamic_axes={k:{0:'batch'} for k in names}, opset_version=17, dynamo=False)
    proto = onnx.load(raw)
    nodes = []
    materialized = 0
    for node in proto.graph.node:
        if node.op_type == 'Constant' and len(node.attribute) == 1 and node.attribute[0].name == 'value':
            t = onnx.TensorProto();t.CopyFrom(node.attribute[0].t);t.name=node.output[0];proto.graph.initializer.append(t);materialized += 1
        else:nodes.append(node)
    del proto.graph.node[:];proto.graph.node.extend(nodes)
    public = {v.name for v in proto.graph.output};aliases={};kept=[]
    def resolve(x):
        while x in aliases:x=aliases[x]
        return x
    for node in proto.graph.node:
        if node.op_type == 'Identity' and node.output[0] not in public:aliases[node.output[0]]=resolve(node.input[0])
        else:kept.append(node)
    for node in kept:
        for i,v in enumerate(node.input):node.input[i]=resolve(v)
    del proto.graph.node[:];proto.graph.node.extend(kept)
    proto, sharing = share_identical_expressions(proto)
    official = ROOT / 'third_party/unused'
    old_meta = {x.key:x.value for x in onnx.load(AGENT/'agent.onnx').metadata_props}
    helper.set_model_props(proto, {**old_meta, 'status':'ZERO_REVERSE_GATE_STRUCTURE_ONLY_NOT_DEPLOYED', 'base_agent_sha256':sha(AGENT/'agent.onnx'), 'reverse_gate':'clip_linear292_1_zero_init', 'packed_softmax':'true', 'normalization_profile':'legacy'})
    onnx.checker.check_model(proto)
    final = out/'agent.onnx';onnx.save(proto, final)
    manifest = {
        'status':'EXPORTED_REQUIRES_CPU_GATES_NOT_TRAINED_NOT_DEPLOYED', 'created_at':datetime.now().astimezone().isoformat(),
        'agent':str(final), 'sha256':sha(final), 'raw_sha256':sha(raw), 'base_agent_sha256':sha(AGENT/'agent.onnx'),
        'nodes':len(proto.graph.node), 'raw_nodes':len(onnx.load(raw).graph.node), 'constants_materialized':materialized,
        'identity_aliases_removed':len(aliases), 'exact_expression_sharing':sharing,
        'initializer_elements':sum(int(np.prod(t.dims)) for t in proto.graph.initializer),
        'single_initializer_max':max(int(np.prod(t.dims)) for t in proto.graph.initializer),
        'motion_parameters_retained':1592212, 'image_parameters_retained':225920, 'base_nav_parameters_retained':78296, 'new_gate_parameters':293,
        'normalization_profile':'legacy', 'packed_softmax':True, 'state_layout':{'gait':'0:4','gru26':'4:30','protocol':30,'relative_yaw_div10':31},
        'zero_gate_function':'vx_base-g*(vx_base+.25); vy/yaw unchanged; g=clip(linear(context292),0,1)',
        'base_checkpoint_values_exact':all(preserved.values()), 'preserved_checkpoint_rows':preserved,
        'packed_zero_gate_vs_original_unpacked_torch_real305_max_abs':source_vs_unpacked,
        'gradient_smoke':smoke, 'gate_bce_gradient':gate_grad, 'optimizer_steps':0,
        'inputs_source':str(RUN), 'real_cases':305,
        'files':{str(p):sha(p) for p in [source_path,nav_path,image_path,decoder_path,clock_path,Path(__file__),ROOT/'sim/v12/learned_reverse_gate.py',ROOT/'sim/v12/full_moe_allowed_core.py']},
        'limitations':['No SGD, physics, deployment, or new task-success evidence.', 'Approximate49-to405 history adapter preserved, not lossless450 history.', 'BCEWithLogits on raw reverse logit is mandatory: clipped command path is zero-gradient at the tested0 boundary in thisTorch build.', 'Packed-max finite-precision differences must be measured; no unqualified bitwise claim.'],
    }
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ['sha256','nodes','initializer_elements','gradient_smoke','gate_bce_gradient','packed_zero_gate_vs_original_unpacked_torch_real305_max_abs']},indent=2))


if __name__ == '__main__':
    main()
