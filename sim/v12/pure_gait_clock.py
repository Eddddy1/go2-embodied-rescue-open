# SPDX-License-Identifier: Apache-2.0
"""Route-independent four-value gait oscillator from the existing motion API.

Settling, sinusoidal phase and enable are motor timing, not route stages.
The compact graph never reads RGB, LiDAR, world pose or checkpoint progress.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PureGaitClock(nn.Module):
    def __init__(self,rotation,initial,settle=.8,activation_mode='legacy_soft'):
        super().__init__();self.settle=settle;self.activation_mode=activation_mode
        if activation_mode not in ('legacy_soft','hysteresis'):raise ValueError('unknown motion activation mode')
        self.register_buffer('phase_select',torch.eye(4)[:,:2]);self.register_buffer('clock_select',torch.eye(4)[:,2:3]);self.register_buffer('enabled_select',torch.eye(4)[:,3:4])
        self.register_buffer('imu_select',torch.eye(8)[:,6:7]);self.register_buffer('rotation',torch.tensor(rotation,dtype=torch.float32));self.register_buffer('initial',torch.tensor(initial,dtype=torch.float32)[None])
        self.register_buffer('sum3',torch.ones(3,1))
        if activation_mode=='hysteresis':
            gain=float(2**28)
            self.register_buffer('activation_weight',torch.tensor([[gain,.02*gain]]))
            self.register_buffer('activation_bias',torch.tensor([-.10*gain]))
    def forward(self,motion_state,command,sensor_meta):
        clock=motion_state@self.clock_select;imu=sensor_meta@self.imu_select
        settled=torch.clamp((clock-(self.settle-.02))/.02,0,1)
        drive=command*settled*imu;speed=(F.relu(drive)+F.relu(0.-drive))@self.sum3
        moving=(torch.clamp((speed-.09)/.01,0,1) if self.activation_mode=='legacy_soft' else
                torch.clamp(F.linear(torch.cat((speed,motion_state@self.enabled_select),dim=1),self.activation_weight,self.activation_bias),0,1))
        phase=(motion_state@self.phase_select)*moving
        next_phase=(phase@self.rotation+(1-motion_state@self.enabled_select)*self.initial)*moving
        next_clock=torch.clamp(clock+.02*imu,0,self.settle+.02)
        return torch.cat((next_phase,next_clock,moving),dim=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--calibration-index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);index=json.loads(a.calibration_index.read_text());x=[];y=[]
    for e in index['episodes']:
        if e['split']!='train' or not e['valid_demo']:continue
        f=np.load(Path(e['path']).with_suffix('.inputs.npz'));s=f['state'][:,:4];mask=(s[:-1,3]>.9)&(s[1:,3]>.9)
        x.append(s[:-1,:2][mask]);y.append(s[1:,:2][mask])
    rotation=np.linalg.lstsq(np.concatenate(x).astype(np.float64),np.concatenate(y).astype(np.float64),rcond=None)[0]
    angle=math.atan2(rotation[1,0]-rotation[0,1],rotation[0,0]+rotation[1,1]);period_estimate=2*math.pi*.02/angle
    period=round(period_estimate,6);angle=2*math.pi*.02/period
    # Fit only the known physical oscillator period, then use an orthogonal
    # FP32 rotation instead of preserving accumulated regression noise.
    rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]],np.float32);initial=np.array([math.sin(angle),math.cos(angle)],np.float32)
    model=PureGaitClock(rotation,initial).eval();rows=[]
    with torch.no_grad():
        for e in index['episodes']:
            if not e['valid_demo']:continue
            f=np.load(Path(e['path']).with_suffix('.inputs.npz'));s=f['state'][:,:4];meta=f['sensor_meta'];cmd=f['command'];observed=0.;rollout=0.;state=torch.zeros(1,4)
            for k in range(len(s)-1):
                target=s[k+1:k+2];one=model(torch.from_numpy(s[k:k+1]),torch.from_numpy(cmd[k:k+1]),torch.from_numpy(meta[k:k+1]));state=model(state,torch.from_numpy(cmd[k:k+1]),torch.from_numpy(meta[k:k+1]))
                observed=max(observed,float(np.max(np.abs(one.numpy()-target))));rollout=max(rollout,float(np.max(np.abs(state.numpy()-target))))
            rows.append({'path':e['path'],'split':e['split'],'one_step_max_difference':observed,'free_run_max_difference':rollout})
    torch.onnx.export(model,(torch.zeros(1,4),torch.zeros(1,3),torch.zeros(1,8)),a.output/'clock.onnx',input_names=['motion_state','command','sensor_meta'],output_names=['next_motion_state'],dynamic_axes={n:{0:'batch'} for n in ('motion_state','command','sensor_meta','next_motion_state')},opset_version=17,dynamo=False)
    report={'scope':'pure motor oscillator only, no navigation/route fields','period_estimate_s':period_estimate,'period_used_s':period,'settle_s':.8,'rotation':rotation.tolist(),
        'rows':rows,'maximum_one_step':max(x['one_step_max_difference'] for x in rows),'maximum_free_run':max(x['free_run_max_difference'] for x in rows),
        'clock_sha256':hashlib.sha256((a.output/'clock.onnx').read_bytes()).hexdigest()}
    (a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items() if k!='rows'})


if __name__=='__main__':main()
