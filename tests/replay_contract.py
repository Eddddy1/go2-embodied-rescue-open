# SPDX-License-Identifier: Apache-2.0
"""Compare native rollouts without requiring bitwise equivalence across CPUs.

The captured state and archive hashes remain exact. Two replays on the same
runner must be bitwise identical; cross-runner archived discrete outcomes and
physical metrics must remain within fixed, explicit tolerances. Any drift outside
these limits fails CI and prints the actual/expected values.
"""
import math,re

def assert_native_replay(case, actual, repeated, reference, discrete, numeric):
    case.assertRegex(reference["trace_sha256"],r"^[a-f0-9]{64}$")
    case.assertEqual(actual["trace_sha256"],repeated["trace_sha256"],"same-runner trace is not deterministic")
    case.assertEqual(actual,repeated,"same-runner metrics are not deterministic")
    if actual["trace_sha256"]!=reference["trace_sha256"]:
        print("Cross-runner trace differs; checking fixed physical tolerances.",actual["trace_sha256"],reference["trace_sha256"],flush=True)
    for key in discrete:
        case.assertEqual(actual[key],reference[key],f"discrete replay {key}")
    deviations={}
    for key,tolerance in numeric.items():
        a,b=actual[key],reference[key]
        if a is None or b is None:
            case.assertEqual(a,b,f"missing replay {key}")
        else:
            case.assertTrue(math.isfinite(a) and math.isfinite(b),f"nonfinite {key}")
            deviations[key]={"actual":a,"archive":b,"absolute_delta":abs(a-b),"tolerance":tolerance}
    print("Replay numeric deltas:",deviations,flush=True)
    for key,row in deviations.items():
        case.assertLessEqual(row["absolute_delta"],row["tolerance"],f"cross-runner metric drift {key}: {row}")
