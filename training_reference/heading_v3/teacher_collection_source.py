# SPDX-License-Identifier: Apache-2.0
"""Privileged motion feasibility / demonstration generator, NOT an Agent.

Public route and simulator pose select teacher commands. They never become
motion-network inputs. Optional short predictive sampling uses cloned physics
states for offline teaching only, inspired by MuJoCo MPC's sampling approach.
An autonomous submission must replace this teacher with legal-observation
decisions and pass independent closed-loop evaluation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort

from sim.v9.episode_rules import EpisodeTracker
from sim.v9.runtime import V9Runtime
from sim.v9.sensors import V9Sensors, BatchedV9Sensors, pack_agent_inputs
from sim.v9.task import load_task


def wrap(angle): return (angle+math.pi)%(2*math.pi)-math.pi


def pursuit(truth,target,speed):
    delta=np.asarray(target[:2])-truth['xyz'][:2]
    distance=float(np.linalg.norm(delta))
    error=wrap(math.atan2(delta[1],delta[0])-truth['yaw'])
    c,s=math.cos(truth['yaw']),math.sin(truth['yaw'])
    lateral=-s*delta[0]+c*delta[1]
    forward=min(speed,max(.18,.65*distance))*max(0.,math.cos(error))
    if abs(error)>.65: forward=0.
    side=np.clip(.70*lateral,-.20,.20)*np.clip((.65-abs(error))/.30,0,1)
    return np.array([forward,side,np.clip(1.5*error,-.6,.6)],np.float32),distance,error


def legal(task,xyz):
    return any(np.all(xyz>=np.asarray(r['low'])) and np.all(xyz<=np.asarray(r['high']))
               for r in task.manifest['rules']['legal_regions'])


class Motion:
    def __init__(self,path):
        options=ort.SessionOptions();options.intra_op_num_threads=options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
        if [v.name for v in self.session.get_inputs()]!=['obs','rgb','state','sensor_meta','command_override']:
            raise ValueError('demonstration-only command override model required')
    def reset(self): pass
    def step(self,obs,rgb,meta,state,command):
        action,next_state=self.session.run(None,{'obs':obs,'rgb':rgb,'sensor_meta':meta,
                                                'state':state,'command_override':command[None]})
        if not np.isfinite(action).all() or not np.isfinite(next_state).all():
            raise FloatingPointError('nonfinite motion-network result')
        return np.clip(action[0],-1,1),np.clip(next_state,-100,100)


def sample_command(runtime,motion,state,packet,nominal,target,horizon,*,feedback=False,
                   route=None,waypoint=0,speed=.45,radius=.3,no_lateral=False):
    """Offline state-aware sampler; never part of the submitted policy."""
    perturbations=np.array([[0,0,0],[.12,0,0],[-.12,0,0],
                            [0,.14,.25],[0,-.14,-.25],[0,0,.45],[0,0,-.45],[-.35,0,0],[-.30,0,0]],np.float32)
    candidates=np.clip(nominal[None]+perturbations,[-.20,-.22,-.75],[.60,.22,.75])
    best=(float('inf'),nominal.copy());costs=[]
    for index,command in enumerate(candidates):
        branch=copy.copy(runtime);branch.data=mujoco.MjData(runtime.model)
        mujoco.mj_copyData(branch.data,runtime.model,runtime.data)
        branch.previous_action=runtime.previous_action.copy();branch.last_target=runtime.last_target.copy()
        memory=state.copy();cost=0.;cursor=waypoint
        for step in range(round(horizon/.02)):
            if feedback:
                truth=branch.truth()
                if cursor<len(route)-1 and np.linalg.norm(truth['xyz'][:2]-np.asarray(route[cursor][:2]))<=radius:
                    cursor+=1
                limit=speed if truth['upright']>.96 else min(speed,.25)
                requested,_,_=pursuit(truth,route[cursor],limit)
                command=np.clip(requested+perturbations[index],[-.2,-.22,-.75],[.6,.22,.75])
            if no_lateral:command[1]=0.
            obs,rgb,meta=pack_agent_inputs(branch.proprioception(),branch.task.command,packet,float(branch.data.time))
            action,memory=motion.step(obs,rgb,meta,memory,command.astype(np.float32))
            before=sum(w.number for w in branch.data.warning)
            branch.step_action(action);truth=branch.truth()
            if sum(w.number for w in branch.data.warning)>before or truth['upright']<.70 or not legal(branch.task,truth['xyz']):
                cost+=10000.;break
            cost+=.02*(30*max(0.,.96-truth['upright'])**2+.002*float(np.max(np.abs(branch.data.qvel)))**2)
        final=branch.truth();end_target=route[cursor] if feedback else target
        distance=float(np.linalg.norm(final['xyz'][:2]-np.asarray(end_target[:2])))
        delta=np.asarray(end_target[:2])-final['xyz'][:2]
        angle=wrap(math.atan2(delta[1],delta[0])-final['yaw'])
        cost+=8*distance+.15*angle**2+.02*float(np.sum(command**2))-4*(cursor-waypoint)
        costs.append(float(cost))
        if cost<best[0]:best=(float(cost),(perturbations[index] if feedback else command).astype(np.float32).copy())
    return best[1],costs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=27112751)
    p.add_argument('--seconds',type=float,default=180.);p.add_argument('--speed',type=float,default=.45)
    p.add_argument('--radius',type=float,default=.30);p.add_argument('--no-progress-timeout',type=float,default=12.)
    p.add_argument('--start-offset',type=float,nargs=3,default=(0.,0.,0.))
    p.add_argument('--sampling',action='store_true');p.add_argument('--horizon',type=float,default=.40)
    p.add_argument('--no-lateral',action='store_true')
    p.add_argument('--feedback-sampling',action='store_true')
    p.add_argument('--preempt-descent',action='store_true')
    p.add_argument('--record-physics',action='store_true',help='offline reset snapshots, never policy inputs')
    p.add_argument('--constant-speed-limit',action='store_true',help='match training pursuit without a posture-triggered speed discontinuity')
    p.add_argument('--contact-planning',action='store_true',help='offline contact-aware teacher A*, not a policy input')
    p.add_argument('--path-lookahead',type=int,default=3,help='forward local path samples for tracking')
    p.add_argument('--batched-sensors',action='store_true')
    p.add_argument('--terminal-hold',type=float,default=0.,help='extra stationary goal examples for training only')
    p.add_argument('--replay-agent-prefix',type=Path,help='offline DAgger: replay real Agent actions, then execute corrective teacher')
    p.add_argument('--prefix-seconds',type=float,default=0.)
    a=p.parse_args()
    if a.contact_planning and a.sampling:p.error('compare contact planning and predictive sampling separately')
    if bool(a.replay_agent_prefix)!=(a.prefix_seconds>0):p.error('prefix report and positive prefix seconds required together')
    if a.replay_agent_prefix and a.record_physics:p.error('prefix replay is a navigation dataset, not a reset pool')
    paths=[a.output,a.output.with_suffix('.jsonl'),a.output.with_suffix('.inputs.npz')]
    if any(x.exists() for x in paths):raise FileExistsError('output exists')
    if min(a.seconds,a.speed,a.radius,a.no_progress_timeout,a.horizon)<=0 or a.radius>.3:
        raise ValueError('invalid diagnostic configuration')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    task=load_task(a.task);motion=Motion(a.model);runtime=V9Runtime(task,motion);runtime.reset(start_offset=a.start_offset)
    tracker=EpisodeTracker(task);sensor_type=BatchedV9Sensors if a.batched_sensors else V9Sensors
    sensors=sensor_type(runtime.model,runtime.data,task.sensors,rng=np.random.default_rng(a.seed))
    state=np.zeros((1,32),np.float32);packet=None;waypoint=0;best_distance=float('inf');last_progress=0.
    trace=[];rows={k:[] for k in ('observations','sensor_meta','state','command','actions','time_s','terminal')}
    rgb_frames=[];rgb_ticks=[];fall_frames=warnings=0;minimum_upright=1.;reason='timeout';plans=[]
    physics_rows=[];physics_ticks=[]
    last_plan=-1.;chosen=None;start=time.monotonic()
    contact_planner=None;contact_plans=[];local_path=[];local_index=0;planned_goal=-1;was_elevated=False
    terminal_start=None
    if a.contact_planning:
        from sim.v12.teacher_contact_planner import TeacherContactPlanner
        contact_planner=TeacherContactPlanner(task)
    first_tick=0;prefix_audit=None
    if a.replay_agent_prefix:
        source=json.loads(a.replay_agent_prefix.read_text())
        if list(a.start_offset)!=source['start_offset_xy_yaw']:raise ValueError('prefix replay must use the original starting pose')
        inputs=np.load(a.replay_agent_prefix.with_suffix('.inputs.npz'),allow_pickle=False)
        history=[json.loads(s) for s in a.replay_agent_prefix.with_suffix('.jsonl').read_text().splitlines()]
        first_tick=round(a.prefix_seconds/.02)
        if first_tick>=len(history):raise ValueError('prefix longer than recorded run')
        max_pose_difference=0.
        for tick in range(first_tick):
            truth=runtime.truth();now=tick*.02
            if waypoint<len(task.route) and np.linalg.norm(truth['xyz'][:2]-np.asarray(task.route[waypoint][:2]))<=a.radius:waypoint+=1
            if waypoint>=len(task.route):raise ValueError('prefix already completed teacher route')
            command,_,_=pursuit(truth,task.route[waypoint],a.speed)
            action=np.asarray(history[tick]['action'],np.float32)
            runtime.step_action(action);truth=runtime.truth()
            difference=float(np.max(np.abs(truth['xyz']-np.asarray(history[tick]['truth_xyz']))));max_pose_difference=max(max_pose_difference,difference)
            if difference>1e-5:raise ValueError(f'prefix replay mismatch at {tick}: {difference}')
            step=tracker.update((tick+1)*.02,truth['xyz'],fall_candidate=truth['fallen'])
            fall_frames+=int(step.fall_candidate);minimum_upright=min(minimum_upright,float(truth['upright']))
            if step.fall_candidate or tracker.illegal_region or truth['upright']<.70:raise ValueError('unsafe prefix cannot be promoted to a successful demonstration')
            trace.append({'t':(tick+1)*.02,'truth_xyz':truth['xyz'].tolist(),'truth_yaw':float(truth['yaw']),
                          'upright':float(truth['upright']),'checkpoint':step.checkpoint,'teacher_waypoint':waypoint,
                          'teacher_local_path_cursor':0,'teacher_command':command.tolist(),'action':action.tolist(),
                          'label_provenance':'counterfactual geometric teacher; action executed by original student'})
            for name,value in (('observations',inputs['observations'][tick]),('sensor_meta',inputs['sensor_meta'][tick]),
                ('state',inputs['state'][tick]),('command',command),('actions',action),('time_s',now),('terminal',0.)):
                rows[name].append(np.asarray(value).copy())
        select=inputs['rgb_ticks']<first_tick
        rgb_frames.extend(inputs['rgb_frames'][select]);rgb_ticks.extend(inputs['rgb_ticks'][select])
        state[:,:4]=inputs['state'][first_tick:first_tick+1,:4]
        best_distance=float('inf');last_progress=first_tick*.02
        was_elevated=bool(any(r['truth_xyz'][2]>.55 for r in trace))
        prefix_audit={'source':str(a.replay_agent_prefix.resolve()),'steps':first_tick,'max_xyz_abs_difference':max_pose_difference,
                      'prefix_actions':'original autonomous Agent','prefix_commands':'counterfactual teacher labels, not executed',
                      'suffix_actions':'frozen motion with offline teacher commands'}
    try:
        for tick in range(first_tick,round(a.seconds/.02)):
            now=tick*.02;truth=runtime.truth()
            if waypoint<len(task.route) and np.linalg.norm(truth['xyz'][:2]-np.asarray(task.route[waypoint][:2]))<=a.radius:
                waypoint+=1;best_distance=float('inf');last_progress=now
            complete=waypoint==len(task.route)
            inside_goal=bool(complete and np.linalg.norm(truth['xyz'][:2]-np.asarray(task.route[-1][:2]))<=a.radius)
            if complete:
                if inside_goal and terminal_start is None:terminal_start=now
                if not inside_goal:terminal_start=None
                if terminal_start is not None and now-terminal_start>=a.terminal_hold:
                    reason='all_public_points_reached';break
                local_path=[];local_index=0
            target_index=min(waypoint,len(task.route)-1)
            was_elevated=was_elevated or truth['xyz'][2]>.55
            if a.contact_planning and not complete and waypoint!=planned_goal:
                local_path=[];local_index=0;planned_goal=waypoint
                if was_elevated and truth['xyz'][2]<.42 and task.route[waypoint][2]<.40:
                    origin=[*truth['xyz'][:2],truth['yaw']]
                    if not contact_planner.direct(origin,task.route[waypoint]):
                        t0=time.monotonic();plan=contact_planner.plan(origin,task.route[waypoint])
                        contact_plans.append({'t':now,'waypoint':waypoint,'wall_s':time.monotonic()-t0,**plan})
                        if not plan['success']:reason='teacher_no_contact_free_path';break
                        local_path=plan['path'][1:]
            if packet is None or tick%5==0:
                packet=sensors.sample(now);rgb_frames.append(np.clip(np.rint(packet.rgb*255),0,255).astype(np.uint8));rgb_ticks.append(tick)
            speed=(a.speed if a.constant_speed_limit or truth['upright']>.96 else min(a.speed,.25))
            command,distance,error=pursuit(truth,task.route[target_index],speed)
            if inside_goal:command[:]=0.;distance=0.;error=0.
            if local_index<len(local_path):
                window=np.asarray(local_path[local_index:local_index+8])
                nearest=int(np.argmin(np.linalg.norm(window-truth['xyz'][:2],axis=1)))
                if nearest:
                    local_index+=nearest;best_distance=float('inf');last_progress=now
            while local_index<len(local_path) and np.linalg.norm(truth['xyz'][:2]-np.asarray(local_path[local_index]))<.10:
                local_index+=1;best_distance=float('inf');last_progress=now
            if local_index<len(local_path):
                carrot=min(local_index+a.path_lookahead,len(local_path)-1)
                while carrot>local_index and not contact_planner.direct([*truth['xyz'][:2],truth['yaw']],local_path[carrot]):
                    carrot-=1
                command,distance,error=pursuit(truth,local_path[carrot],min(speed,.28))
                command[1]=0.
                if abs(error)>.25:command[0]=0.
            if a.no_lateral:command[1]=0.
            if distance<best_distance-.04:best_distance=distance;last_progress=now
            if now-last_progress>a.no_progress_timeout:reason='no_goal_progress';break
            # No unconditional short-range veto: a ramp can produce exactly
            # that observation. Predictive teacher safety is checked against
            # actual cloned dynamics, while the final Agent cannot use truth.
            needs_plan=(now-last_progress>1.5 or truth['upright']<.95 or abs(error)>.5)
            if a.preempt_descent:
                needs_plan=needs_plan or runtime.proprioception()['gravity'][0]>.04
            if a.sampling and not complete and needs_plan and now-last_plan>=.4:
                t0=time.monotonic();chosen,costs=sample_command(runtime,motion,state,packet,command,task.route[waypoint],a.horizon,
                       feedback=a.feedback_sampling,route=task.route,waypoint=waypoint,speed=a.speed,radius=a.radius,no_lateral=a.no_lateral)
                plans.append({'t':now,'wall_s':time.monotonic()-t0,'command':chosen.tolist(),'costs':costs});last_plan=now
                if min(costs)>=5000:
                    reason='no_safe_predicted_candidate';break
            # Match the constant-command horizon used in prediction; switching
            # back to pursuit immediately after one good step would invalidate
            # the predicted contact response.
            if a.sampling and chosen is not None and now-last_plan<.4:
                command=(np.clip(command+chosen,[-.2,-.22,-.75],[.6,.22,.75]).astype(np.float32)
                         if a.feedback_sampling else chosen.copy())
                if a.no_lateral:command[1]=0.
            obs,rgb,meta=pack_agent_inputs(runtime.proprioception(),task.command,packet,now)
            if a.record_physics and tick%5==0:
                vector=np.empty(mujoco.mj_stateSize(runtime.model,mujoco.mjtState.mjSTATE_INTEGRATION))
                mujoco.mj_getState(runtime.model,runtime.data,vector,mujoco.mjtState.mjSTATE_INTEGRATION)
                physics_rows.append(vector);physics_ticks.append(tick)
            old=state.copy();action,state=motion.step(obs,rgb,meta,state,command)
            before=sum(w.number for w in runtime.data.warning);runtime.step_action(action)
            warnings+=sum(w.number for w in runtime.data.warning)-before
            truth=runtime.truth();step=tracker.update((tick+1)*.02,truth['xyz'],fall_candidate=truth['fallen'])
            fall_frames+=int(step.fall_candidate);minimum_upright=min(minimum_upright,float(truth['upright']))
            trace.append({'t':(tick+1)*.02,'truth_xyz':truth['xyz'].tolist(),'truth_yaw':float(truth['yaw']),
                          'upright':float(truth['upright']),'checkpoint':step.checkpoint,'teacher_waypoint':waypoint,
                          'teacher_local_path_cursor':local_index,
                          'teacher_command':command.tolist(),'action':action.tolist()})
            for k,value in (('observations',obs[0]),('sensor_meta',meta[0]),('state',old[0]),('command',command),('actions',action),('time_s',now),('terminal',float(inside_goal))):
                rows[k].append(np.asarray(value).copy())
            if tick%500==0:print(json.dumps({'t':now,'ordered_points':tracker.checkpoint,'teacher_waypoint':waypoint,
                                            'xyz_evaluator_only':truth['xyz'].tolist(),'upright':truth['upright']}),flush=True)
            if warnings:reason='physics_warning';break
            if tracker.illegal_region:reason='illegal_region';break
            if step.fall_candidate or truth['upright']<.70:reason='motion_stability_guard';break
    finally:sensors.close()
    report={'status':'PRIVILEGED_MOTION_FEASIBILITY_NOT_AUTONOMOUS_AGENT','task':task.id,'task_version':task.version,
            'model':str(a.model.resolve()),'model_sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),
            'scene_sha256':hashlib.sha256(task.scene.read_bytes()).hexdigest(),'seed':a.seed,
            'configuration':vars(a)|{'task':str(a.task),'model':str(a.model),'output':str(a.output),
                                    'replay_agent_prefix':str(a.replay_agent_prefix) if a.replay_agent_prefix else None},
            'mujoco':mujoco.__version__,'onnxruntime':ort.__version__,'wall_s':time.monotonic()-start,
            'elapsed_s':len(trace)*.02,'checkpoints':tracker.checkpoint,'route_length':len(task.route),
            'checkpoint_events_evaluator_only':tracker.checkpoint_events,'teacher_cursor':waypoint,
            'reason':reason,'min_upright':minimum_upright,'fall_frames':fall_frames,'illegal_region':tracker.illegal_region,
            'physics_warnings':warnings,'predictive_plans':plans,'contact_plans':contact_plans,'prefix_replay_audit':prefix_audit,
            'motion_feasible':bool(reason=='all_public_points_reached' and tracker.checkpoint==len(task.route) and not fall_frames and not tracker.illegal_region and not warnings and minimum_upright>=.70),
            'scope':'public coordinates and simulator state used only by offline teacher; not competition success or legal navigation'}
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in trace))
    np.savez_compressed(a.output.with_suffix('.inputs.npz'),**{k:np.asarray(v,dtype=np.float32) for k,v in rows.items()},
                        rgb_frames=np.asarray(rgb_frames,dtype=np.uint8),rgb_ticks=np.asarray(rgb_ticks,dtype=np.int32),
                        **({'physics_state':np.asarray(physics_rows),'physics_ticks':np.asarray(physics_ticks,dtype=np.int32)} if a.record_physics else {}))
    print(json.dumps({k:report[k] for k in ('status','elapsed_s','wall_s','checkpoints','reason','min_upright','motion_feasible')},indent=2))


if __name__=='__main__':main()
