# SPDX-License-Identifier: Apache-2.0
"""Optimizer-only static inverse-dynamics bounds. Physical actuator cap fixed.

Pinned SSQP v0.3 applies custom bounds via Model.finalize, not constructor.
The reduced inverse-dynamics last 12 constraint rows are the model torque
bounds (source _makeStageIDTorqueConstraints). Explicitly verify actual
finalized bound vector, independent of XML motor control range.
"""
import numpy as np
MODES=("native","static","fr_reserved")
def finalize_options(g,mode):
    if mode not in MODES:raise ValueError(mode)
    if mode=="native":return {}
    model=g["model"];names=list(model.getOrderedActuatedJoints())
    assert len(names)==model.getnu()==12
    assert len(set(names))==12
    assert all(isinstance(n,str) for n in names)
    tau=np.array([12.4 if mode=="fr_reserved" and n=="FR_calf_joint" else 23.5 for n in names],float)
    assert sum(n.startswith("FR_") for n in names)==3
    # 15700 cohort: min clipped physical upper 17.0168 Nm minus max
    # measured PD contribution 4.5971 Nm = 12.4197 -> floor 12.4.
    # Only FR calf, no claim future PD reserve or speed coupling.
    return dict(custom_torque_bounds=tau,custom_velocity_bounds=np.full(12,30.))

def planner_receipt(g,mode):
    model=g["model"];names=list(model.getOrderedActuatedJoints())
    assert str(model.getSolverMode()).endswith("ReducedInverseDynamics")
    assert len(names)==model.getnu()==12
    bound=[]
    for k in range(g["mpc_H"]):
        con=model.getConstraints(k);labels=con.names()
        assert labels[-1]==f"StageIDTorqueConstraints{k}"
        lo=np.asarray(con.lower_bound());hi=np.asarray(con.upper_bound())
        assert len(lo)==len(hi) and len(hi)>=24
        assert np.array_equal(lo[-12:],-hi[-12:])
        vel=hi[-24:-12]
        if mode!="native":
            expected=finalize_options(g,mode)
            assert np.array_equal(hi[-12:],expected["custom_torque_bounds"])
            assert np.array_equal(vel,expected["custom_velocity_bounds"])
        bound.append(dict(stage=k,torque_lower=lo[-12:].tolist(),torque_upper=hi[-12:].tolist(),
            velocity_upper=[float(v) if np.isfinite(v) else None for v in vel],constraint_names=labels))
    # Source MJCF MuJoCo actuator order differs from the physical canonical list.
    return dict(mode=mode,model_joint_names=names,solver_mode=str(model.getSolverMode()),bounds=bound)
