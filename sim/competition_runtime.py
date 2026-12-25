# SPDX-License-Identifier: Apache-2.0
"""Official-asset MuJoCo runner and explicitly diagnostic legacy PD adapters."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import select
import subprocess
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'RL', 'RR') for joint in ('hip', 'thigh', 'calf')]
DEFAULT_POS = np.array([.1, .8, -1.5, -.1, .8, -1.5, .1, 1., -1.5, -.1, 1., -1.5])


@dataclass(frozen=True)
class ControlProfile:
    name: str = 'legacy'
    kp: float = 25.
    kd: float = .5
    action_clip: float = 10.
    action_scale: float = .25
    fr_smoothing: float = .9
    control_dt: float = .02
    pd_each_physics_step: bool = False

    @classmethod
    def named(cls, name):
        if name == 'legacy':
            return cls()
        if name == 'guide':
            return cls(name='guide', kp=40., kd=2., action_clip=1., action_scale=.35, fr_smoothing=1., pd_each_physics_step=True)
        raise ValueError(name)


class PolicyWorker:
    def __init__(self, policy='teacher', python=None):
        self.proc = subprocess.Popen([str(python or sys.executable), '-m', 'sim.legacy_policy_worker', '--policy', policy],
                                     cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        self.metadata = self._read()
        if not self.metadata.get('ready'):
            self.close()
            raise RuntimeError(self.metadata)

    def _read(self):
        if not select.select([self.proc.stdout], [], [], 45.)[0]:
            self.close()
            raise TimeoutError('Legacy inference worker did not answer within 45 s')
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f'Legacy inference worker exited: {self.proc.poll()}')
        response = json.loads(line)
        if 'error' in response:
            raise RuntimeError(response['error'])
        return response

    def request(self, payload):
        self.proc.stdin.write(json.dumps(payload, allow_nan=False)+'\n')
        self.proc.stdin.flush()
        return self._read()

    def reset(self):
        self.request({'reset': True})

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"close":true}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream:
                stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Go2Runtime:
    def __init__(self, scene, worker, profile='legacy', history_velocity='truth', default_pos=None):
        self.scene = Path(scene).resolve()
        self.model = (mujoco.MjModel.from_binary_path(str(self.scene)) if self.scene.suffix == '.mjb'
                      else mujoco.MjModel.from_xml_path(str(self.scene)))
        self.data = mujoco.MjData(self.model)
        self.worker = worker
        self.profile = ControlProfile.named(profile)
        self.default_pos = (
            DEFAULT_POS.copy()
            if default_pos is None
            else np.asarray(default_pos, dtype=float).copy()
        )
        if self.default_pos.shape != (12,) or not np.isfinite(self.default_pos).all():
            raise ValueError('default_pos must be finite with shape (12,)')
        self.history_velocity = history_velocity
        self.joint_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS])
        self.qadr = self.model.jnt_qposadr[self.joint_ids]
        self.vadr = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([self._actuator_for_joint(jid) for jid in self.joint_ids])
        self.base = self._id(mujoco.mjtObj.mjOBJ_BODY, 'base_link')
        self.freejoint = int(self.model.body_jntadr[self.base])
        if self.model.jnt_type[self.freejoint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('Expected a free Go2 base')
        self.base_qadr = int(self.model.jnt_qposadr[self.freejoint])
        self.gyro_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, 'imu_gyro')])
        self.quat_adr = int(self.model.sensor_adr[self._id(mujoco.mjtObj.mjOBJ_SENSOR, 'imu_quat')])
        self.substeps = round(self.profile.control_dt/self.model.opt.timestep)
        if not math.isclose(self.substeps*self.model.opt.timestep, self.profile.control_dt, abs_tol=1e-9):
            raise ValueError('Physics dt must divide 20 ms')
        if not np.all(self.model.actuator_gaintype[self.actuator_ids] == 0):
            raise ValueError('Expected fixed-gain motor actuators')
        if not np.allclose(self.model.actuator_biasprm[self.actuator_ids], 0.):
            raise ValueError('Expected torque motors, not position servos')
        self.last_target = self.default_pos.copy()
        self.previous_action = np.zeros(12)

    def _id(self, kind, name):
        idx = mujoco.mj_name2id(self.model, kind, name)
        if idx < 0:
            raise ValueError(f'Missing required {kind}: {name}')
        return idx

    def _actuator_for_joint(self, jid):
        found = np.flatnonzero(self.model.actuator_trnid[:, 0] == jid)
        if len(found) != 1:
            raise ValueError(f'Expected exactly one actuator for joint {jid}')
        return int(found[0])

    def reset(self, x=0., y=0., z=.4, yaw=0.):
        mujoco.mj_resetData(self.model, self.data)
        a = self.base_qadr
        self.data.qpos[a:a+7] = [x, y, z, math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        self.data.qpos[self.qadr] = self.default_pos
        self.data.qvel[:] = 0.
        self.data.ctrl[:] = 0.
        self.last_target[:] = self.default_pos
        self.previous_action[:] = 0.
        self.worker.reset()
        mujoco.mj_forward(self.model, self.data)

    def proprioception(self):
        quat = self.data.sensordata[self.quat_adr:self.quat_adr+4]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quat)
        return {'gyro': self.data.sensordata[self.gyro_adr:self.gyro_adr+3].tolist(),
                'gravity': (rotation.reshape(3, 3).T @ np.array([0., 0., -1.])).tolist(),
                'q': self.data.qpos[self.qadr].tolist(), 'qd': self.data.qvel[self.vadr].tolist(),
                'previous_action': self.previous_action.tolist()}

    def step(self, command, estimated_linear_velocity=None):
        cmd = np.asarray(command, dtype=float)
        if cmd.shape != (3,) or not np.isfinite(cmd).all():
            raise ValueError('Expected finite vx, vy, yaw_rate')
        if hasattr(self.worker, "set_runtime_time"):
            self.worker.set_runtime_time(float(self.data.time))
        obs = self.proprioception()
        obs['command'] = cmd.tolist()
        if self.worker.metadata['policy'] == 'history':
            if self.history_velocity == 'truth':
                vel = np.empty(6)
                # mjOBJ_BODY local axes are the inertial principal frame.
                # The policy expects base_link axes, selected by mjOBJ_XBODY.
                mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.base, vel, 1)
                obs['linear_velocity'] = vel[3:].tolist()
            elif estimated_linear_velocity is not None:
                obs['linear_velocity'] = np.asarray(estimated_linear_velocity).tolist()
            else:
                raise ValueError('History policy requires an explicit legal velocity estimate')
        action = np.clip(np.asarray(self.worker.request(obs)['action']), -self.profile.action_clip, self.profile.action_clip)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError('Malformed policy action')
        target = self.default_pos+self.profile.action_scale*action
        target[3:6] = self.last_target[3:6]+self.profile.fr_smoothing*(target[3:6]-self.last_target[3:6])
        self.last_target[:] = target
        self.previous_action[:] = action
        # Preserve legacy 50 Hz held torque; guide diagnostic uses 500 Hz PD.
        for _ in range(self.substeps):
            if _ == 0 or self.profile.pd_each_physics_step:
                torque = self.profile.kp*(target-self.data.qpos[self.qadr])-self.profile.kd*self.data.qvel[self.vadr]
                limits = self.model.actuator_ctrlrange[self.actuator_ids]
                self.data.ctrl[:] = 0.
                self.data.ctrl[self.actuator_ids] = np.clip(torque, limits[:, 0], limits[:, 1])
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError('Non-finite MuJoCo physical state')

    def truth(self):
        """Evaluation only: never pass this object into the navigator."""
        velocity = np.empty(6, dtype=float)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                                 self.base, velocity, 0)
        r = self.data.xmat[self.base].reshape(3, 3)
        xyz = self.data.xpos[self.base].copy()
        return {'xyz': xyz, 'linear_velocity_world': velocity[3:].copy(),
                'angular_velocity_world': velocity[:3].copy(),
                'yaw': math.atan2(r[1, 0], r[0, 0]),
                'tilt': math.acos(float(np.clip(r[2, 2], -1., 1.))),
                'fallen': bool(r[2, 2] < math.cos(1.) or xyz[2] < .12),
                'base_contact': any(self.model.geom_bodyid[c.geom1] == self.base or self.model.geom_bodyid[c.geom2] == self.base for c in self.data.contact)}

    def metadata(self):
        return {'scene': str(self.scene), 'mujoco': mujoco.__version__, 'python': sys.version,
                'nq': self.model.nq, 'nv': self.model.nv, 'nu': self.model.nu, 'ngeom': self.model.ngeom,
                'control': asdict(self.profile), 'physics_dt': self.model.opt.timestep,
                'actuator_mapping': dict(zip(JOINTS, self.actuator_ids.tolist())),
                'history_velocity': self.history_velocity if self.worker.metadata['policy'] == 'history' else None,
                'history_velocity_frame': ('base_link_body' if self.history_velocity == 'truth' else 'caller_estimate')
                if self.worker.metadata['policy'] == 'history' else None,
                'policy': self.worker.metadata, 'claim': 'local_diagnostic_not_official_agent'}
