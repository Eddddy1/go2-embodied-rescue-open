# SPDX-License-Identifier: Apache-2.0
"""Offline checks for boundaries that matter before any hardware integration."""
import unittest
import numpy as np

from real_robot.command import CommandPreparer
from real_robot.navigation import NavigationInput, NavigationModule
from sim.v12.astar_dwa_navigation import Cell, ObservedGrid, Pose2D, Velocity2D


class PreparationTests(unittest.TestCase):
    def frame(self, **changes):
        args = dict(pose=Pose2D(0., 0., 0.), velocity=Velocity2D(),
                    pose_stamp_s=1., map_stamp_s=1., localization_valid=True,
                    terrain_valid=True)
        args.update(changes)
        return NavigationInput(**args)

    def nav(self, free=True):
        grid = ObservedGrid(60, 60, .1, (-3., -3.))
        if free:
            grid.fill(Cell.FREE)
        return NavigationModule(grid, [(1., 0.)])

    def test_external_measured_pose_drives_open_map(self):
        r = self.nav().step(self.frame(), 1.)
        self.assertEqual(r['status'], 'TRACKING')
        self.assertGreater(r['command'][0], 0.)

    def test_unknown_support_is_not_drivable(self):
        r = self.nav(free=False).step(self.frame(), 1.)
        self.assertEqual(r['command'], [0., 0., 0.])
        self.assertIn('UNKNOWN', r['status'])

    def test_missing_support_stops_even_on_obstacle_free_projection(self):
        r = self.nav().step(self.frame(terrain_valid=False), 1.)
        self.assertEqual(r['status'], 'TERRAIN_UNVERIFIED')
        self.assertEqual(r['command'], [0., 0., 0.])

    def test_stale_future_and_invalid_localization_stop(self):
        cases = [({'pose_stamp_s': .5}, 'POSE_STALE_OR_FUTURE'),
                 ({'map_stamp_s': 1.1}, 'MAP_STALE_OR_FUTURE'),
                 ({'localization_valid': False}, 'LOCALIZATION_INVALID'),
                 ({'pose': Pose2D(float('nan'), 0, 0)}, 'NONFINITE_STATE')]
        for changes, status in cases:
            with self.subTest(status=status):
                r = self.nav().step(self.frame(**changes), 1.)
                self.assertEqual(r['status'], status)
                self.assertEqual(r['command'], [0., 0., 0.])

    def test_clock_reset_requires_explicit_restart(self):
        n = self.nav()
        n.step(self.frame(), 1.)
        with self.assertRaises(ValueError):
            n.step(self.frame(), .5)

    def test_final_goal_is_reacquired_after_measured_stop_drift(self):
        n=self.nav()
        n.step(self.frame(pose=Pose2D(1.,0.,0.)),1.)
        self.assertEqual(n.planner.goal_index,1)
        r=n.step(self.frame(pose=Pose2D(.7,0.,0.),pose_stamp_s=1.1,map_stamp_s=1.1),1.1)
        self.assertEqual(n.planner.goal_index,0)
        self.assertNotEqual(r['status'],'ESTIMATED_WAYPOINTS_COMPLETE')

    @staticmethod
    def command(g, now, **changes):
        args = dict(now_s=now, command_stamp_s=now, state_stamp_s=now,
                    permitted=True, localization_valid=True)
        args.update(changes)
        return g.step([9., -9., 9.], **args)

    def test_command_is_limited_and_never_published(self):
        g = CommandPreparer()
        self.command(g, 0.)
        for i in range(1, 51):
            r = self.command(g, i*.02)
            self.assertLessEqual(max(abs(np.asarray(r['velocity'])/g.limits)), 1.+1e-6)
        self.assertEqual(r['transport'], 'NONE_SHADOW_ONLY')
        np.testing.assert_allclose(r['velocity'], [.3, -.15, .5])

    def test_watchdog_stops_and_cannot_catch_up_acceleration(self):
        g = CommandPreparer()
        self.command(g, 0.)
        self.command(g, .02)
        r = self.command(g, .5)
        self.assertEqual(r['operation'], 'StopMove')
        self.assertEqual(r['reason'], 'CONTROL_LOOP_GAP')
        r = self.command(g, .52)
        np.testing.assert_allclose(r['velocity'], [.008, -.006, .016])

    def test_invalid_or_stale_or_unpermitted_commands_stop(self):
        cases = [({'command_stamp_s': .5}, 'COMMAND_STALE_OR_FUTURE'),
                 ({'state_stamp_s': 1.1}, 'STATE_STALE_OR_FUTURE'),
                 ({'permitted': False}, 'NOT_PERMITTED_OR_LOCALIZED')]
        for kwargs, reason in cases:
            with self.subTest(reason=reason):
                r = self.command(CommandPreparer(), 1., **kwargs)
                self.assertEqual(r['operation'], 'StopMove')
                self.assertEqual(r['reason'], reason)
        r = CommandPreparer().step([np.nan, 0., 0.], now_s=1., command_stamp_s=1.,
                                  state_stamp_s=1., permitted=True, localization_valid=True)
        self.assertEqual(r['reason'], 'INVALID_COMMAND')


if __name__ == '__main__':
    unittest.main()
