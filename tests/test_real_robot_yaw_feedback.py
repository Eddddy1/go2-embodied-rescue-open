# SPDX-License-Identifier: Apache-2.0
import unittest
import numpy as np
from real_robot.yaw_feedback import YawRateFeedback, PlanarVelocityFeedback


class YawFeedbackTests(unittest.TestCase):
    def test_demand_zero_releases_integrator_and_requests_zero(self):
        f=YawRateFeedback()
        for _ in range(100):
            self.assertLessEqual(abs(f.step(.4,[0,0,0],[0,0,-1],.02)),.8)
        self.assertEqual(f.step(0,[0,0,.4],[0,0,-1],.02),0.)
        self.assertEqual(f.integral,0.)

    def test_saturation_does_not_wind_up(self):
        f=YawRateFeedback()
        for _ in range(500):
            f.step(.5,[0,0,0],[0,0,-1],.02)
        self.assertEqual(f.integral,0.)

    def test_roll_projection_matches_known_yaw_rate(self):
        f=YawRateFeedback()
        roll=.3
        g=[0,-np.sin(roll),-np.cos(roll)]
        gyro=[0,.4*np.sin(roll),.4*np.cos(roll)]
        for _ in range(300):
            f.step(.4,gyro,g,.02)
        self.assertAlmostEqual(f.filtered_rate,.4,places=8)

    def test_clock_gap_and_invalid_attitude_reject(self):
        f=YawRateFeedback()
        for gyro,g,dt in [([0,0,0],[0,0,-1],.2),([0,0,0],[1,0,0],.02),
                          ([0,0,np.nan],[0,0,-1],.02)]:
            with self.assertRaises(ValueError):
                f.step(.4,gyro,g,dt)

    def test_planar_feedback_uses_measurement_and_zero_clears(self):
        f=PlanarVelocityFeedback()
        r=f.step([.05,0,.2],[0,0],[0,0,0],[0,0,-1],.02)
        self.assertGreater(r[0],.05)
        self.assertEqual(r[1],0.)
        r=f.step([0,0,0],[.2,.1],[0,0,.1],[0,0,-1],.02)
        self.assertEqual(r,[0.,0.,0.])
        np.testing.assert_array_equal(f.integral,np.zeros(2))


if __name__=='__main__':
    unittest.main()
