# SPDX-License-Identifier: Apache-2.0
import unittest
from replay_contract import assert_native_replay

class ReplayContractTests(unittest.TestCase):
    def test_preserves_same_runner_determinism_and_fixed_numeric_gate(self):
        old={"trace_sha256":"a"*64,"success":False,"position":1.}
        near={"trace_sha256":"b"*64,"success":False,"position":1.00001}
        assert_native_replay(self,near,near.copy(),old,("success",),{"position":.001})
        with self.assertRaises(AssertionError):
            assert_native_replay(self,near,old,old,("success",),{"position":.001})
        far={**near,"position":1.01}
        with self.assertRaises(AssertionError):
            assert_native_replay(self,far,far.copy(),old,("success",),{"position":.001})
        changed={**near,"success":True}
        with self.assertRaises(AssertionError):
            assert_native_replay(self,changed,changed.copy(),old,("success",),{"position":.001})
