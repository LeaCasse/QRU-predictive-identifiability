import unittest
import numpy as np

from experiments.channel_probes import binomial_risks, shots_for_error, verify
from experiments.latent_monitoring import filter_branch, propagate


class ProbeAndMonitoringChecks(unittest.TestCase):
    def test_dephasing_and_phase_are_different_access(self):
        d=verify()
        self.assertLess(d['affine_max_error'],2e-14)
        g=np.array([r['gamma'] for r in d['rows']])
        gaps=np.array([r['phase_gap'] for r in d['rows']])
        np.testing.assert_allclose(gaps,2*g*np.sqrt(.6),atol=5e-15)
        np.testing.assert_allclose([r['calibrated_gap'] for r in d['rows']],2*g,atol=5e-15)
        self.assertLess(max(r['passive_max_error'] for r in d['rows']),3e-15)

    def test_finite_shot_risk_and_budget(self):
        self.assertEqual(binomial_risks(1.,1),(0.,0.))
        self.assertEqual(binomial_risks(0.,1),(.5,1.))
        for g in (.12,.3,.7):
            n=shots_for_error(g)
            self.assertLessEqual(binomial_risks(g,n)[0],.05)
            self.assertGreater(binomial_risks(g,n-1)[0],.05)
            self.assertAlmostEqual(binomial_risks(g,1)[1],1-g*g)

    def test_passive_and_reacquisition(self):
        for h in (0,.005,.02,.2):
            pri,post=filter_branch(np.zeros(100,dtype=int),.8,h)
            np.testing.assert_array_equal(pri,np.full(100,.5))
            np.testing.assert_array_equal(post,np.full(100,.5))
        signs=np.array([-1]*80 + [1]*160)
        _,static=filter_branch(signs,.8,0)
        _,switch=filter_branch(signs,.8,.01)
        self.assertGreater(static[100],.9)
        self.assertLess(static[-1],.1)  # no posterior saturation in the recursion
        self.assertLess(switch[85],.1)
        self.assertAlmostEqual(propagate(.97,.01,5),.5+(.97-.5)*.98**5)
