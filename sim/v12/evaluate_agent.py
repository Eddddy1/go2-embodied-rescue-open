# SPDX-License-Identifier: Apache-2.0
"""Exercise a v2 Agent and its lifecycle in a local reference scene.

This diagnostic does not run a Detector and is not the organizer's executor.
The evaluator uses scene truth only for checkpoint/goal scoring, never as an
Agent input. Robot resets preserve the accumulated clock and scored progress.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from sim.v9.episode_rules import EpisodeTracker
from sim.v9.runtime import V9Runtime
from sim.v9.sensors import V9Sensors, BatchedV9Sensors, pack_agent_inputs
from sim.v9.task import load_task
from sim.v12.agent_worker import V12AgentWorker
from sim.v12.lifecycle import V12Lifecycle


def _in_goal(task, xyz):
    """Evaluator-only public reference geometry; independent of checkpoint score."""
    return bool(np.linalg.norm(np.asarray(xyz[:2]) - np.asarray(task.route[-1][:2])) <= task.waypoint_radius_m)


def _reset_transient_tracker_state(tracker):
    # A return to the start does not erase scored checkpoints or latched events.
    tracker.hold_start = None
    tracker.fall_start = None
    tracker.fall_hold_s = 0.0


def _strict_completion(end_accepted, tracker, metrics, route_length):
    """User-requested full-route gate, separate from a legal end event.

    The reference lifecycle may accept an end request in the goal region even
    when a checkpoint was missed; that event is not a full-route success.
    """
    return bool(end_accepted and _strict_navigation_complete(tracker, metrics, route_length))


def _strict_navigation_complete(tracker, metrics, route_length):
    """Motion/navigation gate independent of the finish-perception module."""
    return bool(tracker.checkpoint == route_length
                and not tracker.fall_detected and not tracker.illegal_region
                and metrics["fall_frames"] == 0 and metrics["physics_warnings"] == 0
                and metrics["reset_events"] == 0
                and metrics.get("sustained_rollover_events", 0) == 0
                and metrics["consecutive_end_high_steps"] == 0
                and metrics["consecutive_start_high_steps"] == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-start-calls", type=int, default=1,
                        help="local guard for a model that has not started; pre-start calls do not advance physics")
    parser.add_argument("--start-offset", type=float, nargs=3, default=(0., 0., 0.), metavar=("DX_M", "DY_M", "DYAW_RAD"))
    parser.add_argument("--record-inputs", action="store_true")
    parser.add_argument("--record-rgb", action="store_true",
                        help="also archive fresh 64x64 legal RGB frames as uint8 with their control ticks")
    parser.add_argument("--batched-sensors",action="store_true")
    parser.add_argument("--stop-on-unsafe-motion",action="store_true",help="additional local failure guard at upright<0.70")
    parser.add_argument("--stall-abort-s",type=float,default=0.,help="local failure guard for no measured translation or rotation; 0 disables")
    parser.add_argument("--navigation-only", action="store_true",
                        help="evaluation-only stop at full-route entry; no checkpoint truth is sent to the Agent and no model end signal is generated")
    parser.add_argument("--progress-every-s", type=float, default=0.,
                        help="emit evaluator-only progress summaries at this interval; 0 disables")
    args = parser.parse_args()
    if args.record_rgb and not args.record_inputs:
        parser.error("--record-rgb requires --record-inputs")
    task = load_task(args.task)
    if task.manifest.get("control_contract") != "go2-agent-v2":
        parser.error("task must specify the go2-agent-v2 control contract")
    limit = task.episode_s if args.max_seconds is None else args.max_seconds
    if (not math.isfinite(limit) or limit <= 0 or args.max_start_calls < 1
            or not math.isfinite(args.progress_every_s) or args.progress_every_s < 0):
        parser.error("max seconds and max start calls must be positive")
    if abs(limit / .02 - round(limit / .02)) > 1e-7:
        parser.error("max seconds must be a multiple of the 0.02 s control interval")
    paths = {"report": args.output, "trace": args.output.with_suffix(".jsonl"),
             "events": args.output.with_suffix(".events.jsonl"),
             "inputs": args.output.with_suffix(".inputs.npz")}
    if len(set(paths.values())) != len(paths):
        parser.error("output path must not collide with a diagnostic file")
    for name in ("report", "trace", "events", *(('inputs',) if args.record_inputs else ())):
        if paths[name].exists():
            raise FileExistsError(paths[name])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    lifecycle = V12Lifecycle(limit)
    tracker = EpisodeTracker(task)
    metrics = {"sensor_frames": 0, "agent_calls": 0, "waiting_calls": 0, "reset_events": 0,
               "fall_frames": 0, "checkpoint_events": 0, "illegal_region_frames": 0,
               "diagnostic_water_box_frames": 0, "physics_warnings": 0,
               "end_high_steps": 0, "start_high_steps": 0,
               "consecutive_end_high_steps": 0, "consecutive_start_high_steps": 0,
               "min_upright": 1., "low_upright_frames": 0, "sustained_rollover_events": 0}
    trace, obs_rows, meta_rows, state_rows, signals, times = [], [], [], [], [], []
    rgb_rows, rgb_ticks = [], []
    failure_reason = None
    ticks = 0
    previous_start_high = previous_end_high = False
    low_upright_since = None
    rollover_latched = False
    full_route_reached_s = None
    last_movement_time=0.;movement_anchor=None
    start_wall = time.monotonic()
    progress_ticks = max(1, round(args.progress_every_s / .02)) if args.progress_every_s else 0
    with contextlib.ExitStack() as stack:
        worker = stack.enter_context(V12AgentWorker(args.model))
        runtime = V9Runtime(task, worker)
        runtime.reset(start_offset=args.start_offset)
        sensor_type=BatchedV9Sensors if args.batched_sensors else V9Sensors
        sensors = sensor_type(runtime.model, runtime.data, task.sensors, rng=np.random.default_rng(args.seed))
        stack.callback(sensors.close)
        packet, next_sample = None, 0.
        while lifecycle.phase != "ended":
            now = ticks * .02
            truth = runtime.truth()
            if lifecycle.phase == "running" and now >= limit - 1e-9:
                lifecycle.advance(now, 0, 0, in_goal=_in_goal(task, truth["xyz"]))
                break
            if packet is None or now + 1e-9 >= next_sample:
                packet = sensors.sample(now)
                if args.record_rgb:
                    rgb_rows.append(np.clip(np.rint(packet.rgb*255),0,255).astype(np.uint8))
                    rgb_ticks.append(ticks)
                next_sample = now + float(task.sensors["lidar"]["period_s"])
                metrics["sensor_frames"] += 1
            obs, rgb, meta = pack_agent_inputs(runtime.proprioception(), task.command, packet, now)
            input_state = worker.state[0].copy()
            output = worker.request(obs, rgb, meta)
            metrics["agent_calls"] += 1
            start_high, end_high = output.episode_start >= .5, output.episode_end >= .5
            metrics["start_high_steps"] += int(start_high)
            metrics["end_high_steps"] += int(end_high)
            metrics["consecutive_start_high_steps"] += int(start_high and previous_start_high)
            metrics["consecutive_end_high_steps"] += int(end_high and previous_end_high)
            previous_start_high, previous_end_high = start_high, end_high
            if args.record_inputs:
                obs_rows.append(obs[0].copy())
                meta_rows.append(meta[0].copy())
                state_rows.append(input_state)
                signals.append([output.episode_start, output.episode_end])
                times.append(now)
            decision = lifecycle.advance(now, output.episode_start, output.episode_end,
                                         in_goal=_in_goal(task, truth["xyz"]))
            if decision.finished:
                break
            if decision.reset_robot:
                metrics["reset_events"] += 1
                trace.append({"t": now, "diagnostic": "robot_reset", "checkpoint": tracker.checkpoint,
                              "truth_xyz_before_reset": truth["xyz"].tolist()})
                # The reset call consumes one local control interval. Model
                # memory, previous action, and physical pose are cleared; the
                # task clock, target deduplication, and score remain intact.
                ticks += 1
                runtime.reset(start_offset=args.start_offset)
                runtime.data.time = ticks * .02
                _reset_transient_tracker_state(tracker)
                packet, next_sample = None, ticks * .02
                continue
            if not decision.apply_action:
                metrics["waiting_calls"] += 1
                if metrics["waiting_calls"] >= args.max_start_calls:
                    failure_reason = "no_episode_start"
                    break
                continue

            previous_time = float(runtime.data.time)
            warning_count = sum(warning.number for warning in runtime.data.warning)
            control = runtime.step_action(output.action)
            warning_count = sum(warning.number for warning in runtime.data.warning) - warning_count
            ticks += 1
            if warning_count or runtime.data.time <= previous_time:
                metrics["physics_warnings"] += max(1, warning_count)
                failure_reason = "physics_warning"
                break
            truth = runtime.truth()
            step = tracker.update(ticks * .02, truth["xyz"], fall_candidate=truth["fallen"])
            metrics["min_upright"] = min(metrics["min_upright"], float(truth["upright"]))
            if truth["upright"] < .35:
                metrics["low_upright_frames"] += 1
                if low_upright_since is None:
                    low_upright_since = ticks * .02
                if ticks * .02 - low_upright_since >= .1 - 1e-9 and not rollover_latched:
                    metrics["sustained_rollover_events"] += 1
                    rollover_latched = True
            else:
                low_upright_since = None
                rollover_latched = False
            if tracker.checkpoint == len(task.route) and full_route_reached_s is None:
                full_route_reached_s = ticks * .02
            metrics["checkpoint_events"] += int(step.checkpoint_reached is not None)
            metrics["fall_frames"] += int(step.fall_candidate)
            metrics["illegal_region_frames"] += int(not step.in_legal_region)
            metrics["diagnostic_water_box_frames"] += int(step.in_water_region)
            trace.append({"t": ticks * .02, "truth_xyz": truth["xyz"].tolist(), "truth_yaw": truth["yaw"],
                          "upright": truth["upright"], "checkpoint": step.checkpoint,
                          "at_goal_evaluator_only": _in_goal(task, truth["xyz"]),
                          "episode_start": output.episode_start, "episode_end": output.episode_end,
                          "lidar_age_s": float(now - packet.stamp_s), "lidar_valid_beams": int(packet.lidar_valid.sum()),
                          "action": control.action.tolist(), "state_abs_max": float(np.max(np.abs(worker.state)))})
            if progress_ticks and ticks % progress_ticks == 0:
                print(json.dumps({"status": "LOCAL_DIAGNOSTIC_IN_PROGRESS", "elapsed_s": round(ticks*.02, 2),
                                  "checkpoints": tracker.checkpoint, "route_length": len(task.route),
                                  "fall_frames": metrics["fall_frames"],
                                  "illegal_region_frames": metrics["illegal_region_frames"],
                                  "reset_events": metrics["reset_events"],
                                  "physics_warnings": metrics["physics_warnings"],
                                  "end_high_steps": metrics["end_high_steps"],
                                  "position_evaluator_only": truth["xyz"].tolist()}), flush=True)
            if tracker.illegal_region:
                failure_reason = "illegal_region"
                break
            if args.stop_on_unsafe_motion and (truth['upright']<.70 or step.fall_candidate):
                failure_reason='unsafe_motion_guard';break
            if args.stall_abort_s:
                current=np.r_[truth['xyz'][:2],truth['yaw']]
                if movement_anchor is None:movement_anchor=current.copy()
                angular=abs((current[2]-movement_anchor[2]+math.pi)%(2*math.pi)-math.pi)
                if np.linalg.norm(current[:2]-movement_anchor[:2])>.06 or angular>.25:
                    movement_anchor=current.copy();last_movement_time=ticks*.02
                if ticks*.02-last_movement_time>args.stall_abort_s:
                    failure_reason='stalled_no_measured_motion';break
            if args.navigation_only and full_route_reached_s is not None:
                break
            if task.manifest["rules"].get("terminate_on_fall") and step.fallen:
                failure_reason = "fall"
                break

    for key, rows in (("trace", trace), ("events", lifecycle.events)):
        with paths[key].open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    if args.record_inputs:
        with paths["inputs"].open("xb") as stream:
            np.savez_compressed(stream, observations=np.asarray(obs_rows, dtype=np.float32),
                                sensor_meta=np.asarray(meta_rows, dtype=np.float32),
                                state=np.asarray(state_rows, dtype=np.float32),
                                signals=np.asarray(signals, dtype=np.float32), time_s=np.asarray(times, dtype=np.float32),
                                **({'rgb_frames':np.asarray(rgb_rows,dtype=np.uint8),
                                    'rgb_ticks':np.asarray(rgb_ticks,dtype=np.int32)} if args.record_rgb else {}))
    end_accepted = bool(lifecycle.events and lifecycle.events[-1].get("reason") == "completed")
    completed = _strict_completion(end_accepted, tracker, metrics, len(task.route))
    navigation_complete = _strict_navigation_complete(tracker, metrics, len(task.route))
    if not completed and failure_reason is None:
        if end_accepted and tracker.checkpoint != len(task.route):
            failure_reason = "episode_ended_before_all_checkpoints"
        elif end_accepted:
            failure_reason = "episode_ended_with_strict_gate_violation"
        else:
            failure_reason = ("navigation_only_evaluation_stop" if args.navigation_only and full_route_reached_s is not None
                              else "timeout" if lifecycle.phase == "ended" else "local_abort")
    report = {"schema": "go2-v12-local-agent-lifecycle-evaluation/1",
              "status": "LOCAL_V2_AGENT_ONLY_DIAGNOSTIC_NOT_OFFICIAL_SCORE", "task": task.id,
              "task_version": task.version,
              "task_manifest_sha256": hashlib.sha256((task.directory / "manifest.json").read_bytes()).hexdigest(),
              "scene_sha256": hashlib.sha256(task.scene.read_bytes()).hexdigest(),
              "sensors_sha256": hashlib.sha256((task.directory / task.manifest["sensor_file"]).read_bytes()).hexdigest(),
              "seed": args.seed, "start_offset_xy_yaw": list(args.start_offset), "time_limit_s": limit,
              "elapsed_s": min(ticks * .02, limit) if lifecycle.start_time_s is not None else 0.,
              "wall_s": time.monotonic() - start_wall, "task_done": completed,
              "navigation_complete": navigation_complete, "navigation_only_evaluation": args.navigation_only,
              "full_route_reached_s": full_route_reached_s,
              "local_failure_guards":{'upright_070':args.stop_on_unsafe_motion,'stall_abort_s':args.stall_abort_s},
              "sensor_implementation":'BatchedV9Sensors' if args.batched_sensors else 'V9Sensors',
              "episode_end_accepted": end_accepted,
              "failure_reason": failure_reason, "checkpoints": tracker.checkpoint, "route_length": len(task.route),
              "checkpoint_events_evaluator_only": tracker.checkpoint_events, "fall_detected": tracker.fall_detected,
              "illegal_region": tracker.illegal_region, "water_box_entered_diagnostic": tracker.water_region_entered,
              "detector_enabled": False, "metrics": metrics, "worker": worker.metadata,
              "worker_timing": worker.timing_summary(), "events": lifecycle.events,
              "trace_path": str(paths["trace"].resolve()), "events_path": str(paths["events"].resolve()),
              "recorded_inputs_path": str(paths["inputs"].resolve()) if args.record_inputs else None,
              "scope": "local Agent only; task_done additionally requires all checkpoints, no fall candidate, reset, out-of-bounds, physics warning or consecutive lifecycle high signals; no PBR, Detector, or platform equivalence"}
    with paths["report"].open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
