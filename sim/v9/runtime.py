# SPDX-License-Identifier: Apache-2.0
"""MuJoCo control runtime for the Go2 interface v1.0.05 reference tasks."""
from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np


JOINT_ORDER = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)
ACTUATOR_ORDER = (
    "FR_hip", "FR_thigh", "FR_calf",
    "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf",
    "RL_hip", "RL_thigh", "RL_calf",
)
DEFAULT_JOINT_POSITION = np.array(
    [0.0, .9, -1.8] * 4,
    dtype=np.float64,
)


@dataclass(frozen=True)
class ControlResult:
    action: np.ndarray
    target: np.ndarray
    torque: np.ndarray


class V9Runtime:
    def __init__(self, task, worker, *, terminate_on_fall=False, control_profile='auto'):
        self.task = task
        self.worker = worker
        if control_profile not in ('auto','legacy','worker'):raise ValueError('unknown control-boundary profile')
        self.worker_control_boundary=(str(task.version).endswith('-pbr') if control_profile=='auto' else control_profile=='worker')
        if self.worker_control_boundary and mujoco.__version__!='3.17.0':raise ValueError('final-PBR training runtime requires MuJoCo3.17.0')
        self.model = mujoco.MjModel.from_binary_path(str(task.scene))
        self.data = mujoco.MjData(self.model)
        self.terminate_on_fall = bool(task.manifest.get("rules", {}).get(
            "terminate_on_fall",
            terminate_on_fall,
        ))
        self.base_id = self._id(mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.joint_ids = np.array([
            self._id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_ORDER
        ], dtype=np.int64)
        self.qadr = self.model.jnt_qposadr[self.joint_ids]
        self.vadr = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([
            self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ACTUATOR_ORDER
        ], dtype=np.int64)
        self.free_joint = int(self.model.body_jntadr[self.base_id])
        if self.model.jnt_type[self.free_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("base_link must have a free joint")
        self.base_qadr = int(self.model.jnt_qposadr[self.free_joint])
        self.gyro_adr = int(self.model.sensor_adr[
            self._id(mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        ])
        self.quat_adr = int(self.model.sensor_adr[
            self._id(mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
        ])
        self.substeps = round(.02 / float(self.model.opt.timestep))
        if self.substeps != 10:
            raise ValueError("v9 tasks require ten 2 ms physics steps per control step")
        self.previous_action = np.zeros(12, dtype=np.float32)
        self.last_target = DEFAULT_JOINT_POSITION.copy()
        self.home=(self.model.key_qpos[0,self.qadr].copy() if self.worker_control_boundary else DEFAULT_JOINT_POSITION.copy())
        if self.worker_control_boundary and (not np.array_equal(self.actuator_ids,np.arange(12)) or not np.array_equal(self.home,DEFAULT_JOINT_POSITION)):
            raise ValueError('final-PBR actuator order/home do not match the verified guide')
        self.control_semantics={'profile':'worker' if self.worker_control_boundary else 'legacy','target_product':'float32' if self.worker_control_boundary else 'float64',
            'forward_after_control':self.worker_control_boundary,'reset':'MJB key0' if self.worker_control_boundary else 'qpos0','kp':40.,'kd':2.,'substeps':self.substeps}

    def action_targets(self,action):
        clipped=np.clip(np.asarray(action,dtype=np.float32 if self.worker_control_boundary else float),-1.,1.)
        delta=(np.float32(.35)*clipped).astype(np.float32).astype(np.float64) if self.worker_control_boundary else .35*clipped
        return self.home+delta

    def _id(self, kind, name):
        identifier = mujoco.mj_name2id(self.model, kind, name)
        if identifier < 0:
            raise ValueError(f"missing required {kind}: {name}")
        return identifier

    def reset(self, *, start_offset=(0.0, 0.0, 0.0)):
        """Reset from the manifest pose, with optional local X/Y/yaw perturbations."""
        offset = np.asarray(start_offset, dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("start offset must contain finite X, Y and yaw offsets")
        self.worker.reset()
        if self.worker_control_boundary:mujoco.mj_resetDataKeyframe(self.model,self.data,0)
        else:mujoco.mj_resetData(self.model, self.data)
        x, y, z = self.task.initial_position
        dx, dy, dyaw = offset
        yaw = self.task.initial_yaw + dyaw
        self.data.qpos[self.base_qadr:self.base_qadr + 7] = [
            x + dx, y + dy, z,
            math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2),
        ]
        self.data.qpos[self.qadr] = self.home
        if self.worker_control_boundary:
            targets=[self.task.manifest.get('target')]+self.task.manifest.get('targets',[])
            for target in targets:
                if target:
                    joint=self.model.jnt(target['joint']).id;address=int(self.model.jnt_qposadr[joint]);self.data.qpos[address:address+3]=target['initial_position']
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.previous_action[:] = 0.0
        self.last_target[:] = self.home
        mujoco.mj_forward(self.model, self.data)

    def proprioception(self):
        quat = np.asarray(self.data.sensordata[self.quat_adr:self.quat_adr + 4], dtype=float)
        rotation = np.empty(9, dtype=float)
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        gyro = np.asarray(self.data.sensordata[self.gyro_adr:self.gyro_adr + 3], dtype=np.float32)
        gravity = np.asarray(-self.data.xmat[self.base_id,6:9] if self.worker_control_boundary else rotation.T @ np.array([0.0, 0.0, -1.0]), dtype=np.float32)
        q = np.asarray(self.data.qpos[self.qadr], dtype=np.float32)
        qd = np.asarray(self.data.qvel[self.vadr], dtype=np.float32)
        return {
            "gyro": gyro,
            "gravity": gravity,
            "q": q,
            "q_delta": (self.data.qpos[self.qadr]-self.home).astype(np.float32) if self.worker_control_boundary else (q-DEFAULT_JOINT_POSITION).astype(np.float32),
            "qd": qd,
            "previous_action": self.previous_action.copy(),
        }

    def base_linear_velocity_body(self):
        """Return base_link-frame linear velocity for legacy history diagnostics."""
        velocity = np.empty(6, dtype=float)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_XBODY,
            self.base_id,
            velocity,
            1,
        )
        result = np.asarray(velocity[3:], dtype=np.float32)
        if not np.isfinite(result).all():
            raise FloatingPointError("non-finite base linear velocity")
        return result

    def step_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("Agent action must be finite [12]")
        clipped = np.clip(action, -1.0, 1.0)
        target = self.action_targets(clipped)
        last_torque = np.zeros(12, dtype=float)
        for _ in range(self.substeps):
            torque = (
                40.0 * (target - self.data.qpos[self.qadr])
                - 2.0 * self.data.qvel[self.vadr]
            )
            limits = self.model.actuator_ctrlrange[self.actuator_ids]
            torque = np.clip(torque, limits[:, 0], limits[:, 1])
            self.data.ctrl[:] = 0.0
            self.data.ctrl[self.actuator_ids] = torque
            mujoco.mj_step(self.model, self.data)
            last_torque = torque
        if self.worker_control_boundary:mujoco.mj_forward(self.model,self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("non-finite MuJoCo state")
        self.previous_action[:] = clipped.astype(np.float32)
        self.last_target[:] = target
        return ControlResult(
            action=clipped.astype(np.float32),
            target=target.astype(np.float32),
            torque=last_torque.astype(np.float32),
        )

    def truth(self):
        rotation = np.asarray(self.data.xmat[self.base_id], dtype=float).reshape(3, 3)
        velocity = np.empty(6, dtype=float)
        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_XBODY,
            self.base_id,
            velocity,
            0,
        )
        xyz = np.asarray(self.data.xpos[self.base_id], dtype=float).copy()
        clearance = float(xyz[2])
        fall_upright_min = float(
            self.task.manifest.get("acceptance", {}).get("fall_upright_min", .35)
        )
        fall_clearance = float(
            self.task.manifest.get("acceptance", {}).get("fall_clearance_m", .08)
        )
        return {
            "xyz": xyz,
            "yaw": math.atan2(rotation[1, 0], rotation[0, 0]),
            "linear_velocity_world": velocity[3:].copy(),
            "angular_velocity_world": velocity[:3].copy(),
            "upright": float(rotation[2, 2]),
            "fallen": bool(rotation[2, 2] < fall_upright_min and clearance < fall_clearance),
        }
