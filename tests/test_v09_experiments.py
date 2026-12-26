# SPDX-License-Identifier: Apache-2.0
import gzip
import hashlib
import json
import unittest
import numpy as np
import torch
from benchmark.fetch_assets import ROOT
from benchmark.physics_benchmark import make_model
from training_public import terrain_peak_recovery_v09 as p
from training_public import terrain_obstacle_route_v09 as r
from training_public.terrain_getup_student_v06 import load


class V09Experiments(unittest.TestCase):
    def test_phase_isolation(self):
        phases = [p.CONFIG[k] for k in ("train", "validation", "test")]
        self.assertEqual(len(set(sum(phases, []))), sum(map(len, phases)))
        groups = [n for v in r.SPLITS.values() for a in v.values() for n in a]
        self.assertEqual(len(set(groups)), 14)
        self.assertTrue(set(groups).isdisjoint(sum(phases, [])))

    def test_archive_exact_states(self):
        counts = []
        for split in ("train", "validation", "test"):
            root = ROOT / "evidence" / "dynamic_fall_v09_data" / ("v09_" + split)
            man = json.loads((root / "manifest.json").read_text())
            binary = root / "states.npz"
            self.assertEqual(hashlib.sha256(binary.read_bytes()).hexdigest(), man["state_file_sha256"])
            counts.append(sum(row["status"] == "DYNAMIC_FALL" for row in man["rows"]))
            with np.load(binary, allow_pickle=False) as z:
                for i, row in enumerate(man["rows"]):
                    for prefix, key in (("state", "state_sha256"), ("trigger", "state_at_trigger_sha256")):
                        a = z[f"{prefix}_{i}"]
                        self.assertTrue(np.isfinite(a).all())
                        self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest(), row[key])
        self.assertEqual(counts, [12, 11, 19])

    def test_peak_report_does_not_promote(self):
        with gzip.open(ROOT / "evidence" / "terrain_peak_recovery_v09.json.gz", "rt") as f:
            report = json.load(f)
        self.assertEqual(report["actual_search"]["candidate_rollouts"], 192)
        self.assertEqual(report["actual_search"]["actual_candidate_control_steps"], 25381)
        self.assertEqual(report["candidate_peak_gate"], {"validation": False, "test": False})
        self.assertEqual(report["selected"], "v06")
        with np.load(ROOT / "models" / "terrain_peak_recovery_v09_candidate.npz", allow_pickle=False) as z:
            self.assertTrue(np.array_equal(z["params"], p.ZERO))
        for split, n in (("validation", 11), ("test", 19)):
            rows = report[split]["arms"]
            for arm in rows.values():
                self.assertEqual(arm["summary"]["all"]["eligible"], n)
                self.assertEqual(p.summary(arm["trials"]), arm["summary"])
            self.assertFalse(p.gate(rows["candidate"], rows["v06"]))
            self.assertFalse(p.gate(rows["candidate"], rows["v08_recenter"]))

    def test_route_report_pairing(self):
        with gzip.open(ROOT / "evidence" / "terrain_obstacle_route_v09.json.gz", "rt") as f:
            report = json.load(f)
        total = 0
        for split in report["results"].values():
            sets = [{(x["terrain"], x["seed"]) for x in arm["trials"]} for arm in split.values()]
            self.assertTrue(all(x == sets[0] for x in sets))
            for a in split.values():
                self.assertEqual(r.stats(a["trials"]), a["summary"])
                total += len(a["trials"])
                for row in a["trials"]:
                    if row["status"] == "OBSTACLE_CONTACT":
                        self.assertGreater(row["obstacle_peak_force_N"], r.OBSTACLE_FORCE_THRESHOLD)
                        self.assertGreaterEqual(row["contact_substeps_above_threshold"], 1)
                    for event in row["events"]:
                        if event["event"] == "HANDOFF_REPLAN":
                            self.assertTrue(event["continuity"])
        self.assertEqual(total, 42)
        self.assertTrue(all(a["summary"]["success"] == 0 for a in report["results"]["test"].values()))

    def test_astar_detour(self):
        blocked = r.mask_known()
        path = r.astar(np.array([.6, 0.]), np.array([2., 0.]), blocked)
        self.assertGreater(len(path), 1)
        self.assertTrue(all(not blocked[r.nearest(q)] for q in path))
        self.assertGreater(max(abs(q[1]) for q in path), .3)

    def test_native_no_change_candidate(self):
        cache = ROOT / ".asset_cache"
        if not (cache / "policy/exported/policy.onnx.data").exists():
            self.skipTest("fetch assets")
        torch.set_num_threads(1)
        group = ROOT / "evidence/dynamic_fall_v09_data/v09_test"
        manifest = json.loads((group / "manifest.json").read_text())
        i = next(i for i, row in enumerate(manifest["rows"]) if row["status"] == "DYNAMIC_FALL" and row["direction"] == -1)
        with np.load(group / "states.npz", allow_pickle=False) as z:
            state = z[f"state_{i}"].copy()
        m = make_model(manifest["rows"][i]["terrain"], cache)
        actor = load(ROOT / "models/terrain_getup_student_v06.npz")
        mirror = p.Reflect(actor)
        base = p.rollout(m, state, actor, mirror)
        zero = p.rollout(m, state, actor, mirror, p.ZERO)
        self.assertEqual(base, zero)


if __name__ == "__main__":
    unittest.main()
