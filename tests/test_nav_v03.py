# SPDX-License-Identifier: Apache-2.0
import unittest
import tempfile
from pathlib import Path
import math
import numpy as np
from training_public.nav_v03 import C, family, rotated_scan, model_scene, ROOT
from training_public.nav_v01 import raycast
from benchmark.fetch_assets import ensure_assets
import mujoco

class NavV03Tests(unittest.TestCase):
    def test_split_disjoint(self):
        blocks=[set(range(*[C[k][0],C[k][1]+1])) for k in ['kinematic_layouts','native_train_layouts','validation_layouts','aggregation_layouts']]
        blocks += [set(C[k]) for k in ['test_layouts','stress_layouts','retention_layouts']]
        for i in range(len(blocks)):
            for j in range(i):self.assertFalse(blocks[i]&blocks[j])
    def test_box_scan_rotation(self):
        # A box centered two metres ahead, rotated 90 degrees: half x = local half y.
        boxes=np.array([[2.,0.,.2,.5,.25,math.pi/2]])
        d=rotated_scan(boxes,np.zeros(2),0.)
        self.assertAlmostEqual(float(d[0]),2.-.18-.5,places=6)
        self.assertEqual(d.shape,(72,))
    def test_new_scene_contains_three_rotated_boxes(self):
        boxes,goal=family(3403);self.assertEqual(len(boxes),3)
        cache=ensure_assets(ROOT/".asset_cache");m=model_scene(cache,"unit_v03",boxes,goal)
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) for i in range(m.ngeom)]
        self.assertEqual(sum((n or "").startswith("obstacle_") for n in names),3)
        for i,b in enumerate(boxes):
            k=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,f"obstacle_{i}")
            self.assertAlmostEqual(float(m.geom_quat[k,3]),math.sin(b[5]/2),places=6)
    def test_archive_restores_and_shards_exactly(self):
        from training_public.nav_v02 import archive,restore
        from training_public.nav_v03_dataset import split,join
        from training_public.nav_v03 import EpisodeSampler
        rng=np.random.default_rng(5)
        episodes=[(rng.normal(size=(n,150)).astype(np.float32),rng.normal(size=(n,3)).astype(np.float32),rng.integers(0,3,n)) for n in (12,17,31)]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"archive.npz";archive(p,episodes);r=restore(p)
            # All episode slices share a single array allocation, not one whole archive per episode.
            self.assertIs(r[0][0].base,r[1][0].base)
            split(p,Path(tmp)/"shards",2);join(Path(tmp)/"shards",Path(tmp)/"joined.npz")
            for a,b in zip(episodes,restore(Path(tmp)/"joined.npz")):
                for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
            x,y,s,m=EpisodeSampler(r,4).sample(rng,5)
            self.assertEqual(tuple(x.shape),(5,48,150))
