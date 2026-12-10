import unittest,json,copy
from pathlib import Path
from dataclasses import replace
import numpy as np
from ucf.config import Config
from ucf.engine import Simulator,Action
from ucf.workload import generate,tape_hash
from ucf.policies import Local,Greedy,base_actions
from ucf.calibration import finite_quantile,Calibration,gate
from ucf.features import observe
from ucf.predictor import Predictor,dispersion
from ucf.network import Dynamics,NumpyDynamics

class Mechanisms(unittest.TestCase):
    def setUp(self):
        self.c=replace(Config(),nodes=4,duration=240,warmup=40)
        self.s=Simulator(self.c,generate(self.c,91000),91000)
        self.s.run_until(1);self.s.boundary(0)
    def test_tape_reproducible(self):self.assertEqual(tape_hash(generate(self.c,91000)),tape_hash(generate(self.c,91000)))
    def test_other_seed_differs(self):self.assertNotEqual(tape_hash(generate(self.c,91000)),tape_hash(generate(self.c,91001)))
    def test_same_action_pair_zero(self):
        ref=base_actions(self.s);t=self.s.paired(ref,ref);self.assertEqual(t['delta'],0);self.assertEqual(t['reference']['cohort'],t['candidate']['cohort'])
    def test_pair_does_not_mutate(self):
        before=copy.deepcopy(self.s.nodes);seq=self.s.seq;ref=base_actions(self.s);self.s.paired(ref,ref)
        self.assertEqual(self.s.seq,seq);self.assertEqual(self.s.time,1);np.testing.assert_equal(self.s.nodes[0].used,before[0].used)
    def test_atomic_invalid_table(self):
        self.s.install({});old=copy.deepcopy(self.s.previous)
        with self.assertRaises(ValueError):self.s.install({(0,0):Action(2,1e9)})
        self.assertEqual(self.s.previous,old)
    def test_credit_exclusive(self):
        for j in range(self.c.nodes):self.assertTrue(np.all(self.s.reserved(j)<=self.s.capacity(j)*(1-self.c.protection)+1e-8))
    def test_safe_no_multihop(self):
        s=Simulator(self.c,generate(self.c,91002),91002).run(Greedy());self.assertEqual(s.capacity_violations,0);self.assertLessEqual(max(s.hops.values()),1)
    def test_deadlines_resolved(self):
        s=Simulator(self.c,generate(self.c,91003),91003).run(Local());self.assertTrue(all(r.id in s.outcomes for r in s.tape if r.bucket==0))
    def test_quantile_insufficient(self):self.assertIsNone(finite_quantile([1,2],.1))
    def test_quantile_order(self):self.assertEqual(finite_quantile(list(range(10)),.1),9)
    def test_variance_not_standard_error(self):
        x=np.array([[1,3],[3,5]]);self.assertAlmostEqual(dispersion(x)[1],2.)
    def test_invalid_age(self):
        p=dict(age=1000,support=0,mean=1,u=0,risk=0,risk_u=0,ref_risk=0,ref_u=0,active=True)
        self.assertEqual(gate(p,self.c,Calibration(),support_threshold=10)[1],'stale')
    def test_numpy_gru_matches(self):
        import torch
        z=dict(np.load('artifacts/model/gru_0.npz'));net=Dynamics(z['center'],z['scale']);net.load_state_dict({k:torch.tensor(v) for k,v in z.items()})
        x=observe(self.s,0)['x'][None];a=np.zeros((1,x.shape[2],14),dtype='float32')
        with torch.no_grad():pt=net(torch.tensor(x),torch.tensor(a))
        pn=NumpyDynamics('artifacts/model/gru_0.npz').forward(x,a)
        for k in pt:np.testing.assert_allclose(pt[k].numpy(),pn[k],rtol=5e-5,atol=.002)
    def test_prediction_same_action_zero(self):
        m=Predictor('artifacts/model');o=observe(self.s,0);ref=base_actions(self.s);p=m.compare(o,self.c,91000,(0,0),ref,ref)
        self.assertEqual(p['mean'],0);self.assertEqual(p['u'],0)
    def test_prediction_has_no_future_tape(self):
        m=Predictor('artifacts/model');o=observe(self.s,0);ref=base_actions(self.s)
        self.assertNotIn('tape',o);p=m.compare(o,self.c,91000,(0,0),ref,ref);self.assertTrue(np.isfinite(p['risk']))
    def test_zero_path_equal(self):
        c=replace(self.c,cpu_front=0,dpu_front=0,cpu_delivery=.018,dpu_delivery=.018)
        a=Simulator(c,generate(c,91005),91005,'CPU').run(Local());b=Simulator(c,generate(c,91005),91005,'DPU').run(Local());self.assertEqual(a.done,b.done)
if __name__=='__main__':unittest.main()
