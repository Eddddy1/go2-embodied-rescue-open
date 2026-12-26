import numpy as np
from types import SimpleNamespace
from training_public import terrain_origin_gap_v13 as v

def test_seed_disjoint_and_teacher_domain():
    seeds=[s for rows in v.SEEDS.values() for s in rows]
    assert len(seeds)==len(set(seeds))
    assert all(.345<=p['distance']<=.395 for p in v.CANDIDATES)
    assert np.isclose(v.CENTER,-.47)
    assert np.isclose(v.TARGET_X,1.89)

def test_entrance_actual_pose_and_velocity():
    q=np.array([.66,-.47,.34,1,0,0,0])
    e=SimpleNamespace(data=SimpleNamespace(qpos=q,qvel=np.zeros(6),xmat=np.array([[1,0,0,0,1,0,0,0,1]])),base=0)
    assert v.entrance_ok(e)
    q[1]=-.36
    assert not v.entrance_ok(e)
    q[1]=-.47;e.data.qvel[0]=.2
    assert not v.entrance_ok(e)

def test_partial_cross_not_success():
    s=v.summary([{'success':False,'passed_x':True,'status':'FALL','events':[]}])
    assert s['success']==0 and s['passed_x']==1

if __name__=="__main__":
    test_seed_disjoint_and_teacher_domain();test_entrance_actual_pose_and_velocity();test_partial_cross_not_success();print("3 tests passed")
