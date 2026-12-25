# SPDX-License-Identifier: Apache-2.0
"""Behavioral scenarios for the independent observed-map planner."""
import math
import unittest
import numpy as np
from sim.v12.astar_dwa_navigation import (
    AStarDWAPlanner, Cell, DWAConfig, EndpointClass, Footprint,
    ObservedGrid, Pose2D, Ray, Velocity2D, astar, dwa, footprint_status,
)


class NavigationScenarios(unittest.TestCase):
    @staticmethod
    def open_grid():
        g = ObservedGrid(80, 80, .1, (-4., -4.))
        g.fill(Cell.FREE)
        return g

    def test_astar_routes_around_L_obstacle_without_cutting_corner(self):
        g = ObservedGrid(40, 34, .1)
        g.fill(Cell.FREE)
        # L closes the direct eastbound route and its northeast corner.
        for x in range(14, 16):
            for y in range(3, 24):
                g.set_cell((x, y), Cell.OCCUPIED)
        for x in range(14, 26):
            for y in range(22, 24):
                g.set_cell((x, y), Cell.OCCUPIED)
        result = astar(g, (.65, 1.05), (3.15, 1.05), clearance_m=.19)
        self.assertEqual(result.status, 'FOUND')
        self.assertGreater(result.path[:, 1].max(), 2.5)
        self.assertGreater(np.linalg.norm(np.diff(result.path, axis=0), axis=1).sum(), 4.)
        # Independent check against the actual blocked cells, including any
        # diagonal edge: neither crossed cardinal neighbor may be occupied.
        cells = [g.world_to_cell(p) for p in result.path]
        for a, b in zip(cells[:-1], cells[1:]):
            self.assertEqual(g.at(b), Cell.FREE)
            if a[0] != b[0] and a[1] != b[1]:
                self.assertEqual(g.at((a[0], b[1])), Cell.FREE)
                self.assertEqual(g.at((b[0], a[1])), Cell.FREE)

    def test_unknown_is_not_a_shortcut_or_an_open_goal(self):
        g = ObservedGrid(40, 20, .1)
        for y in range(7, 13):
            for x in range(2, 11):
                g.set_cell((x, y), Cell.FREE)
        result = astar(g, (.55, 1.05), (2.55, 1.05))
        self.assertEqual(result.status, 'GOAL_NOT_KNOWN_FREE')
        self.assertEqual(len(result.path), 0)

    def test_diagonal_cannot_pass_between_touching_blocked_cells(self):
        g = ObservedGrid(3, 3, 1.)
        g.fill(Cell.OCCUPIED)
        g.set_cell((0, 0), Cell.FREE, clear_occupied=True)
        g.set_cell((1, 1), Cell.FREE, clear_occupied=True)
        result = astar(g, (.5, .5), (1.5, 1.5))
        self.assertEqual(result.status, 'NO_KNOWN_FREE_PATH')

    def test_rotated_rectangle_corner_collides_although_center_is_free(self):
        g = self.open_grid()
        obstacle = g.world_to_cell((.28, .28))
        g.set_cell(obstacle, Cell.OCCUPIED)
        pose = Pose2D(0., 0., math.pi/4)
        self.assertEqual(g.at(g.world_to_cell((0., 0.))), Cell.FREE)
        self.assertEqual(footprint_status(g, pose, Footprint()), Cell.OCCUPIED)
        outcome = dwa(g, pose, Velocity2D(), [(0., 0.), (2., 0.)])
        self.assertEqual(outcome.status, 'CURRENT_FOOTPRINT_OCCUPIED')
        self.assertTrue(np.array_equal(outcome.command.array(), np.zeros(3)))

    def test_open_area_moves_forward_within_acceleration_window(self):
        g = self.open_grid()
        cfg = DWAConfig()
        planner = AStarDWAPlanner(g, [(2., 0.)], config=cfg)
        result = planner.step(Pose2D(0., 0., 0.), Velocity2D(), 0.)
        self.assertEqual(result.status, 'TRACKING')
        self.assertGreater(result.command.vx, 0.)
        self.assertLessEqual(abs(result.command.vx), cfg.acceleration[0]*cfg.control_dt+1e-12)
        self.assertLessEqual(abs(result.command.vy), cfg.acceleration[1]*cfg.control_dt+1e-12)
        self.assertLessEqual(abs(result.command.yaw_rate), cfg.acceleration[2]*cfg.control_dt+1e-12)
        self.assertTrue(result.diagnostics['braking_tail_checked'])

    def test_closed_chamber_stops_instead_of_pushing_or_blind_turning(self):
        g = self.open_grid()
        low, high = g.world_to_cell((-.7, -.7)), g.world_to_cell((.7, .7))
        for x in range(low[0], high[0]+1):
            g.set_cell((x, low[1]), Cell.OCCUPIED)
            g.set_cell((x, high[1]), Cell.OCCUPIED)
        for y in range(low[1], high[1]+1):
            g.set_cell((low[0], y), Cell.OCCUPIED)
            g.set_cell((high[0], y), Cell.OCCUPIED)
        planner = AStarDWAPlanner(g, [(2., 0.)])
        result = planner.step(Pose2D(0., 0., 0.), Velocity2D(), 0.)
        self.assertEqual(result.status, 'NO_KNOWN_FREE_PATH')
        self.assertTrue(np.array_equal(result.command.array(), np.zeros(3)))

    def test_current_footprint_unknown_is_not_ignored(self):
        g = self.open_grid()
        g.set_cell(g.world_to_cell((-.2, 0.)), Cell.UNKNOWN)
        result = dwa(g, Pose2D(0, 0, 0), Velocity2D(), [(0, 0), (2, 0)])
        self.assertEqual(result.status, 'CURRENT_FOOTPRINT_UNKNOWN')
        self.assertEqual(result.command.vx, 0.)

    def test_reduced_near_return_defaults_unknown_not_wall_or_cleared_endpoint(self):
        g = ObservedGrid(40, 40, .05, (-1., -1.))
        p = Pose2D(0., 0., 0.)
        near = Ray(0., .12)
        result = g.update_rays(p, [near])
        self.assertEqual(result.occupied_updates, 0)
        self.assertEqual(result.uncertain_endpoints, 1)
        self.assertEqual(g.at(g.world_to_cell((.12, 0.))), Cell.UNKNOWN)
        g.update_rays(p, [Ray(0., .12, EndpointClass.WALL)])
        self.assertEqual(g.at(g.world_to_cell((.12, 0.))), Cell.OCCUPIED)
        # Uncertain/terrain evidence cannot erase an existing wall.
        g.update_rays(p, [Ray(0., .12, EndpointClass.TERRAIN)])
        self.assertEqual(g.at(g.world_to_cell((.12, 0.))), Cell.OCCUPIED)

    def test_terrain_endpoint_needs_positive_caller_traversability_evidence(self):
        g = ObservedGrid(40, 40, .05, (-1., -1.))
        p = Pose2D(0., 0., 0.)
        ray = Ray(0., .2, EndpointClass.TERRAIN)
        g.update_rays(p, [ray])
        self.assertEqual(g.at(g.world_to_cell((.2, 0.))), Cell.UNKNOWN)
        g.update_rays(p, [ray], terrain_is_traversable=True)
        self.assertEqual(g.at(g.world_to_cell((.2, 0.))), Cell.FREE)

    def test_observed_static_pose_triggers_replan_not_command_integrated_progress(self):
        g = self.open_grid()
        cfg = DWAConfig(no_progress_timeout=1.)
        nav = AStarDWAPlanner(g, [(2., 0.)], config=cfg)
        nav.step(Pose2D(0., 0., 0.), Velocity2D(), 0.)
        result = nav.step(Pose2D(0., 0., 0.), Velocity2D(), 1.2)
        self.assertIn('NO_ESTIMATED_PATH_PROGRESS', result.replan_reasons)
        self.assertTrue(result.replan_requested)

    def test_explicit_clear_ray_updates_interior_but_unknown_default_does_not(self):
        g = ObservedGrid(30, 20, .1, (-1., -1.))
        p = Pose2D(0., 0., 0.)
        g.update_rays(p, [Ray(0., .7)])
        self.assertEqual(g.at(g.world_to_cell((.3, 0))), Cell.UNKNOWN)
        g.update_rays(p, [Ray(0., .7, EndpointClass.WALL, clear_ray=True)])
        self.assertEqual(g.at(g.world_to_cell((.3, 0))), Cell.FREE)
        self.assertEqual(g.at(g.world_to_cell((.7, 0))), Cell.OCCUPIED)

    def test_episode_reset_clears_goal_history_and_map(self):
        g = self.open_grid()
        nav = AStarDWAPlanner(g, [(0., 0.)])
        self.assertEqual(nav.step(Pose2D(0, 0, 0), Velocity2D(), 3.).goal_index, 1)
        nav.reset()
        self.assertEqual(nav.goal_index, 0)
        self.assertTrue(np.all(g.data == Cell.UNKNOWN))
        nav.step(Pose2D(0, 0, 0), Velocity2D(), 0.)

    def test_braking_tail_checks_obstacle_beyond_short_rollout(self):
        g = self.open_grid()
        # Current rectangle front ends near .37m; wall begins .8m away.
        for y in range(20, 60):
            g.set_cell(g.world_to_cell((.8, (y-40)*.1)), Cell.OCCUPIED)
        cfg = DWAConfig(horizon=.1, acceleration=(.5,.5,1.), braking_deceleration=(.05,.05,.1))
        outcome = dwa(g, Pose2D(0.,0.,0.), Velocity2D(.3,0.,0.), [(0.,0.), (2.,0.)], config=cfg)
        self.assertEqual(outcome.status, 'NO_ADMISSIBLE_BRAKING_TRAJECTORY')
        self.assertTrue(any(k.startswith('BRAKING_') for k in outcome.diagnostics['rejected']))
        self.assertEqual(outcome.command.vx, 0.)


if __name__ == '__main__':
    unittest.main()
