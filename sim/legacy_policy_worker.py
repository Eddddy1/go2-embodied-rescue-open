# SPDX-License-Identifier: Apache-2.0
"""JSON-lines CPU inference bridge for the preserved Python 3.11 Torch environment.

Keeps the official Python 3.12 / MuJoCo runtime independent of the old Torch
installation. This is a local diagnostic adapter, not the competition Agent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

DEFAULT_POS = np.array([.1, .8, -1.5, -.1, .8, -1.5,
                        .1, 1., -1.5, -.1, 1., -1.5], dtype=np.float32)
# The bundle is local to this workspace and may be overridden explicitly when
# moving the workspace. No implicit dependency on another Git worktree.
DEFAULT_BUNDLE = (Path(__file__).resolve().parents[1] / 'results' / 'competition_v8' /
                  'agent_policy_20261118' / 'bundle')
ADAPTER_HASHES = {
    'public_moe_history_adapter.py': '4c772c4f36601b62c8eec258cd2004e680f8707844183195a30fe3f5750ad2ee',
    'public_moe_linear_velocity_history_adapter.py': 'a1e74210377f4a8406101d4d9b7852c19e7dab2edeb80442286697513b771f6d',
}


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_adapters(adapter_dir):
    observed = {}
    for name, expected in ADAPTER_HASHES.items():
        actual = file_sha256(adapter_dir / name)
        if actual != expected:
            raise ValueError(f'History adapter SHA256 mismatch: {name}')
        observed[name] = actual
    return observed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', choices=['teacher', 'history'], default='teacher')
    p.add_argument('--bundle', type=Path, default=Path(os.environ.get('GO2_POLICY_BUNDLE', DEFAULT_BUNDLE)),
                   help='local bundle directory; GO2_POLICY_BUNDLE also overrides the workspace default')
    p.add_argument('--source', type=Path, default=None, help='explicit teacher checkpoint override')
    p.add_argument('--checkpoint', type=Path, default=None, help='explicit history checkpoint override')
    p.add_argument('--source-sha256', help='required expected SHA256 for --source override')
    p.add_argument('--checkpoint-sha256', help='required expected SHA256 for --checkpoint override')
    args = p.parse_args()
    bundle = args.bundle.resolve()
    if args.source is not None and not args.source_sha256:
        p.error('--source requires --source-sha256')
    if args.checkpoint is not None and not args.checkpoint_sha256:
        p.error('--checkpoint requires --checkpoint-sha256')
    if args.source is None and args.source_sha256:
        p.error('--source-sha256 requires --source')
    if args.checkpoint is None and args.checkpoint_sha256:
        p.error('--checkpoint-sha256 requires --checkpoint')
    args.source = (args.source or bundle / 'artifacts' / 'policy.pt').resolve()
    args.checkpoint = (args.checkpoint or bundle / 'artifacts' / 'history.pt').resolve()
    torch.set_num_threads(1)
    digest = file_sha256(args.source)
    expected_source = args.source_sha256 or 'bde5210a8114aa08bb0c611e49def1482faa1b2441673e5681374c30b935e32e'
    if digest.lower() != expected_source.lower():
        raise ValueError('Teacher checkpoint SHA256 mismatch')
    checkpoint_digest = None
    if args.policy == 'history':
        checkpoint_digest = file_sha256(args.checkpoint)
        expected_checkpoint = args.checkpoint_sha256 or '000c7a09dc361d779cb4a8791b2d9dc7bd6b17374cd25907a48ef8aeeb551ab6'
        if checkpoint_digest.lower() != expected_checkpoint.lower():
            raise ValueError('History checkpoint SHA256 mismatch')
    adapter_hashes = None
    if args.policy == 'teacher':
        policy = torch.jit.load(str(args.source), map_location='cpu').eval()
        if int(policy.num_single_obs) != 45 or int(policy.history_len) != 10:
            raise ValueError('Expected 45-dimensional observation and 10-frame history')
    else:
        adapter_dir = bundle / 'adapters'
        adapter_hashes = verify_adapters(adapter_dir)
        sys.path.insert(0, str(adapter_dir))
        from public_moe_linear_velocity_history_adapter import (
            PublicMoEMultiscaleLinearVelocityHistoryAdapter,
            LINEAR_VELOCITY_ACTOR_INPUT_START,
        )
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if ckpt['config'].get('source_sha256') != digest:
            raise ValueError('History checkpoint source SHA256 mismatch')
        policy = PublicMoEMultiscaleLinearVelocityHistoryAdapter(args.source, num_envs=1, device='cpu')
        policy.step_dt = .02
        policy.actor.load_state_dict(ckpt['actor_state_dict'], strict=True)
        with torch.no_grad():
            policy.actor[0].weight[:, LINEAR_VELOCITY_ACTOR_INPUT_START:].mul_(.5)
        policy.eval()
    order = torch.arange(12, dtype=torch.long)
    policy.reset()
    print(json.dumps({'ready': True, 'torch': torch.__version__, 'numpy': np.__version__,
                      'python': sys.version, 'python_executable': str(Path(sys.executable).resolve()),
                      'policy': args.policy,
                      'source_sha256': digest, 'history_branch_scale': .5 if args.policy == 'history' else None,
                      'checkpoint_sha256': checkpoint_digest,
                      'adapter_sha256': adapter_hashes, 'bundle_path': str(bundle),
                      'history_velocity': 'caller_supplied_unverified' if args.policy == 'history' else None}), flush=True)
    for line in sys.stdin:
        try:
            item = json.loads(line)
            if item.get('close'):
                return
            if item.get('reset'):
                policy.reset()
                print('{"reset":true}', flush=True)
                continue
            gyro = np.asarray(item['gyro'], dtype=np.float32)
            gravity = np.asarray(item['gravity'], dtype=np.float32)
            command = np.asarray(item['command'], dtype=np.float32)
            q = np.asarray(item['q'], dtype=np.float32)
            qd = np.asarray(item['qd'], dtype=np.float32)
            prev = np.asarray(item['previous_action'], dtype=np.float32)
            with torch.inference_mode():
                if args.policy == 'teacher':
                    obs = np.concatenate([gyro*.25, gravity, command*np.array([.5, 1., 1.]), q-DEFAULT_POS, qd*.05, prev]).astype(np.float32)
                    if obs.shape != (45,) or not np.isfinite(obs).all():
                        raise ValueError('Invalid teacher observation')
                    action = policy(torch.from_numpy(obs)[None]).reshape(-1).numpy()
                else:
                    obs = np.zeros((1, 237), dtype=np.float32)
                    obs[0, :48] = np.concatenate([item['linear_velocity'], gyro, gravity, command, q-DEFAULT_POS, qd, prev])
                    if not np.isfinite(obs).all():
                        raise ValueError('Invalid history observation')
                    action = policy(torch.from_numpy(obs), order, order)[0].reshape(-1).numpy()
            if action.shape != (12,) or not np.isfinite(action).all():
                raise ValueError('Non-finite or malformed action')
            print(json.dumps({'action': action.tolist()}, allow_nan=False), flush=True)
        except Exception as exc:
            print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}), flush=True)


if __name__ == '__main__':
    main()
