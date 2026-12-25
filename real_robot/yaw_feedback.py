# SPDX-License-Identifier: Apache-2.0
"""Simulation candidate: bounded yaw-rate feedback using body IMU only.

This is a policy-command adapter, not an actuator controller. Its policy input
bound is a simulation test setting and is not approved for robot operation.
No change is made to the MoE parameters, encoder, history or action convention.
"""
import math
import numpy as np


class YawRateFeedback:
    def __init__(self, *, kp=1., ki=.5, tau_s=.15, max_policy_rate=.8):
        values=(kp,ki,tau_s,max_policy_rate)
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError('positive finite feedback parameters required')
        self.kp,self.ki,self.tau_s,self.max_policy_rate=values
        self.reset()

    def reset(self):
        self.filtered_rate=0.
        self.integral=0.

    def step(self, desired_rate, gyro_body, gravity_body, dt_s):
        gyro=np.asarray(gyro_body,float)
        gravity=np.asarray(gravity_body,float)
        if (gyro.shape!=(3,) or gravity.shape!=(3,)
                or not np.isfinite([desired_rate,dt_s,*gyro,*gravity]).all()
                or abs(np.linalg.norm(gravity)-1)> .02 or not 0 < dt_s <= .1):
            self.reset()
            raise ValueError('valid synchronized IMU and dt in (0,.1] required')
        denominator=gravity[1]**2+gravity[2]**2
        if denominator < .5:
            self.reset()
            raise ValueError('attitude outside supported yaw projection envelope')
        measured=-(gravity[1]*gyro[1]+gravity[2]*gyro[2])/denominator
        alpha=1-math.exp(-dt_s/self.tau_s)
        self.filtered_rate += alpha*(measured-self.filtered_rate)
        if abs(desired_rate)<1e-8:
            self.integral=0.
            return 0.
        error=desired_rate-self.filtered_rate
        candidate=self.integral+error*dt_s
        raw=desired_rate+self.kp*error+self.ki*candidate
        output=float(np.clip(raw,-self.max_policy_rate,self.max_policy_rate))
        # Conditional integration prevents windup against the policy bound.
        if abs(raw)<=self.max_policy_rate or (raw-output)*error < 0:
            self.integral=candidate
        return output


class PlanarVelocityFeedback:
    """Simulation candidate requiring external measured base-frame velocity.

    In oracle simulations the velocity comes from physics truth and is labeled
    as such. Robot operation needs verified odometry; no command integration
    or privilege escalation is hidden here.
    """
    def __init__(self):
        self.yaw=YawRateFeedback()
        self.reset()

    def reset(self):
        self.yaw.reset()
        self.filtered=np.zeros(2)
        self.integral=np.zeros(2)

    def step(self, desired, measured_body_xy, gyro_body, gravity_body, dt_s):
        desired=np.asarray(desired,float)
        measured=np.asarray(measured_body_xy,float)
        if desired.shape!=(3,) or measured.shape!=(2,) or not np.isfinite([*desired,*measured]).all():
            self.reset()
            raise ValueError('finite measured planar body velocity and desired xyz required')
        wz=self.yaw.step(desired[2],gyro_body,gravity_body,dt_s)
        self.filtered+=(1-math.exp(-dt_s/.15))*(measured-self.filtered)
        result=np.zeros(3)
        result[2]=wz
        for i,bound in enumerate((.6,.35)):
            if abs(desired[i])<1e-8:
                self.integral[i]=0.
                continue
            error=desired[i]-self.filtered[i]
            candidate=self.integral[i]+error*dt_s
            raw=desired[i]+2.*error+candidate
            result[i]=np.clip(raw,-bound,bound)
            if abs(raw)<=bound or (raw-result[i])*error<0:
                self.integral[i]=candidate
        return result.tolist()
