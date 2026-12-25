# SPDX-License-Identifier: Apache-2.0
"""Combined-task events from the public Go2 interface 1.0.08, p6 section5.1.

Input is one prediction per DISTINCT fresh RGB frame. Ground-truth boxes and
identities are evaluator-only; they must never be passed into either model.
Independent detection (p5) retains its own frame-level metrics.

The document does not specify the recall denominator or long-range identity
of interrupted false-positive tracks. Therefore three recall scopes and the
contiguous-track interpretation are reported explicitly, never silently
labelled as a complete reproduction of the private scoring implementation.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping
from numbers import Integral

import numpy as np


def box_iou(first, second) -> float:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    intersection = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    union = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod() - intersection
    return float(intersection / union) if union > 0 else 0.0


def _box(value):
    box = np.asarray(value, dtype=float)
    if (box.shape != (4,) or not np.isfinite(box).all() or np.any((box < 0) | (box > 1))
            or np.any(box[:2] > box[2:])):
        raise ValueError("box must be finite normalized xyxy")
    return box


class V12DetectionEventTracker:
    """Deduplicate true targets and contiguous unmatched prediction tracks.

    ``frame_id`` is a monotone fresh-frame identifier (control tick0,5,10,...
    is also valid). Reusing an identifier does not advance any counter.
    One uninterrupted FP track emits once, then stays latched until a low
    confidence frame, a true match, or adjacent predicted IoU below threshold.
    This latch is the minimal contiguous-track reading of p6, not a claim
    about undocumented cross-occlusion tracking in the private executor.
    """

    def __init__(self, confirmation_frames=3, confidence=.5, iou=.5, target_count=None):
        if not isinstance(confirmation_frames, Integral) or confirmation_frames < 1:
            raise ValueError("positive confirmation-frame count required")
        if not 0 <= confidence <= 1 or not 0 <= iou <= 1:
            raise ValueError("confidence and IoU thresholds must be in[0,1]")
        if target_count is not None and (not isinstance(target_count, Integral) or target_count < 0):
            raise ValueError("target_count must be nonnegative or unknown")
        self.required = int(confirmation_frames)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.target_count = int(target_count) if target_count is not None else None
        self.reset()

    def reset(self):
        """Whole task/new round: reset all counts and confirmed identities."""
        self.last_frame_id = None
        self.seen = set()
        self.eligible = set()
        self.confirmed = set()
        self.visible_streaks = {}
        self.event_fp = 0
        self.tp_frames = self.fp_frames = self.fresh_frames = self.visible_frames = 0
        self.events = []
        self.break_tracks()

    def break_tracks(self):
        """Explicitly end consecutive evidence, retaining task scores/IDs."""
        self.match_target = None
        self.match_streak = 0
        self.fp_box = None
        self.fp_streak = 0
        self.fp_track_counted = False
        self.visible_streaks = {target: 0 for target in self.visible_streaks}

    def on_robot_reset(self, *, break_tracks):
        """p9 retains scored/confirmed targets; streak reset is unspecified.

        The caller must select and disclose its track-boundary policy. Fresh
        frame IDs still need to remain monotone over this same task round.
        """
        if break_tracks:
            self.break_tracks()

    def update(self, frame_id, prediction, visible_boxes: Mapping[Hashable, object]):
        if not isinstance(frame_id, Integral) or isinstance(frame_id, bool) or frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        frame_id = int(frame_id)
        if self.last_frame_id is not None:
            if frame_id < self.last_frame_id:
                raise ValueError("fresh frame IDs must not go backwards")
            if frame_id == self.last_frame_id:
                return []
        pred = np.asarray(prediction, dtype=float)
        if pred.shape != (5,) or not np.isfinite(pred).all() or not 0 <= pred[0] <= 1:
            raise ValueError("prediction must contain five finite normalized values")
        box = _box(pred[1:])
        if any(target is None for target in visible_boxes):
            raise ValueError("None is reserved for an unmatched prediction")
        truths = {(target.item() if isinstance(target, np.generic) else target): _box(value)
                  for target, value in visible_boxes.items()}
        self.last_frame_id = frame_id
        self.fresh_frames += 1
        self.visible_frames += int(bool(truths))
        self.seen.update(truths)
        for target in self.seen:
            self.visible_streaks[target] = self.visible_streaks.get(target, 0) + 1 if target in truths else 0
            if self.visible_streaks[target] >= self.required:
                self.eligible.add(target)
        scores = {target: box_iou(box, truth) for target, truth in truths.items()}
        match = max(scores, key=scores.get) if scores else None
        if pred[0] < self.confidence or match is None or scores[match] < self.iou:
            match = None
        emitted = []
        if match is not None:
            self.tp_frames += 1
            self.match_streak = self.match_streak + 1 if self.match_target == match else 1
            self.match_target = match
            self.fp_box = None
            self.fp_streak = 0
            self.fp_track_counted = False
            if self.match_streak >= self.required and match not in self.confirmed:
                self.confirmed.add(match)
                emitted.append({"event": "target_detected", "frame": frame_id,
                                "target_evaluator_id": match, "detection": pred.tolist(),
                                "consecutive_fresh_frames": self.match_streak})
        else:
            self.match_target = None
            self.match_streak = 0
            if pred[0] >= self.confidence:
                self.fp_frames += 1
                connected = self.fp_box is not None and box_iou(box, self.fp_box) >= self.iou
                if connected:
                    self.fp_streak += 1
                else:
                    self.fp_streak = 1
                    self.fp_track_counted = False
                self.fp_box = box.copy()
                if self.fp_streak >= self.required and not self.fp_track_counted:
                    self.event_fp += 1
                    self.fp_track_counted = True
                    emitted.append({"event": "false_positive_track", "frame": frame_id,
                                    "false_track_index": self.event_fp, "detection": pred.tolist(),
                                    "consecutive_fresh_frames": self.fp_streak})
            else:
                self.fp_box = None
                self.fp_streak = 0
                self.fp_track_counted = False
        self.events.extend(emitted)
        return emitted

    def summary(self):
        tp = len(self.confirmed)
        predicted_events = tp + self.event_fp
        return {
            "event_tp": tp, "event_fp": self.event_fp,
            "event_precision": tp / predicted_events if predicted_events else None,
            "visible_target_recall": tp / len(self.seen) if self.seen else None,
            "eligible_target_recall": len(self.confirmed & self.eligible) / len(self.eligible) if self.eligible else None,
            "scene_target_recall": tp / self.target_count if self.target_count else None,
            "seen_targets": sorted(self.seen, key=repr), "eligible_targets": sorted(self.eligible, key=repr),
            "confirmed_targets": sorted(self.confirmed, key=repr), "scene_target_count": self.target_count,
            "strict_frame_precision": self.tp_frames / (self.tp_frames + self.fp_frames) if self.tp_frames + self.fp_frames else None,
            "strict_tp_frames": self.tp_frames, "strict_fp_frames": self.fp_frames,
            "fresh_frames": self.fresh_frames, "visible_frames": self.visible_frames,
            "official_recall_denominator_verified": False,
            "recall_scope_note": "p6 specifies event scoring but not whether denominator is scene, seen, or three-frame-visible targets; all three are reported",
            "fp_track_policy": "one event per uninterrupted high-confidence unmatched track; adjacent predicted IoU threshold; cross-break/global FP identity unspecified",
        }
