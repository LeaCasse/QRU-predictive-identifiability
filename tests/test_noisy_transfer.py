import unittest

import numpy as np

from qru.noise import _layer, density_output
from qru.noisy_fiber import (circuit, geometry, minimum_coherence, mixed_coherences,
                             relaxation_second_harmonic, torus_coefficients)


class NoisyTransfer(unittest.TestCase):
    def test_coherence_bound_and_double_solution(self):
        for r in (.01,.6,.85,.999):
            g=minimum_coherence(r)
            self.assertAlmostEqual(g*np.sqrt(2-g*g),r)
            self.assertLess(geometry(r,0.,g)[1],2e-8)
            with self.assertRaises(ValueError):
                geometry(r,0.,g-1e-5)
        rng=np.random.default_rng(28)
        for _ in range(64):
            a=(rng.uniform(.01,.99))*np.exp(1j*rng.uniform(-np.pi,np.pi))
            b=(1-abs(a)**2)/2*rng.uniform(.03,.98)*np.exp(1j*rng.uniform(-np.pi,np.pi))
            solutions=mixed_coherences(a,b)
            self.assertEqual(len(solutions),2)
            for g in solutions:
                np.testing.assert_allclose(torus_coefficients(circuit(a,a+b,g),g),
                                           [a,b,0],atol=2e-14,rtol=0)
        self.assertEqual(mixed_coherences(.5,.4),())
        np.testing.assert_allclose(mixed_coherences(.5,.375),[np.sqrt(.625)])

    def test_same_forecast_with_distinct_coherence(self):
        a,b=.5,1/(2*np.sqrt(2))
        x=np.linspace(0,7,31); p=np.array([.17,-.45]); alpha=(.87,2.16)
        results=[]
        for g in (1/np.sqrt(2),np.sqrt(3)/2):
            theta=circuit(a,a+b,g)
            theta[:,2]+=p
            results.append(density_output(x,theta,alpha,g))
        np.testing.assert_allclose(*results,atol=2e-14,rtol=0)

    def test_pure_b_roundoff_at_boundary(self):
        for phi in np.linspace(-np.pi,np.pi,81):
            r=.7*np.exp(1j*phi)
            np.testing.assert_allclose(torus_coefficients(circuit(0,r,.7),.7),
                                       [0,r,0],atol=4e-14,rtol=0)

    def test_relaxation_harmonic_against_kraus_operators(self):
        x=np.arange(32)*2*np.pi/32
        rng=np.random.default_rng(95)
        for _ in range(18):
            theta=rng.uniform(-np.pi,np.pi,(2,3)); eta=rng.uniform(.05,.99)
            k0=np.diag([1.,np.sqrt(eta)])
            k1=np.array([[0.,np.sqrt(1-eta)],[0.,0.]])
            y=[]
            for xi in x:
                u1=_layer(theta[0],1,xi);u2=_layer(theta[1],2,xi)
                psi=u1[:,0];rho=np.outer(psi,psi.conj())
                rho=u2@(k0@rho@k0.T+k1@rho@k1.T)@u2.conj().T
                y.append((rho[0,0]-rho[1,1]).real)
            self.assertAlmostEqual((2*np.fft.fft(y)[2]/len(x)),
                                   relaxation_second_harmonic(theta,eta))

    def test_compensated_depth_three_direction(self):
        r=.6; x=np.arange(64)*2*np.pi/64
        errors=[]
        for e in (.002,.001):
            p=(1+np.cos(e))/2; q=np.sin(e)
            u=np.arctan2(q,p)+np.arccos(r/np.hypot(p,q))
            theta=np.array([[e,0,0],[0,np.pi,0],[u,0,0]])
            base=density_output(x,theta,(1,2,4))
            detuned=density_output(x,theta,(1,3,9))
            self.assertAlmostEqual(2*np.fft.fft(base)[1]/len(x),r)
            self.assertAlmostEqual(2*np.fft.fft(detuned)[1]/len(x),np.sin(u)*q)
            errors.append(np.mean((base-r*np.cos(x))**2))
        np.testing.assert_allclose(errors[0]/errors[1],16.,rtol=.004)
