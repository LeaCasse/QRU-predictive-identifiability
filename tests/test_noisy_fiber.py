import unittest,itertools
import numpy as np
from qru.noisy_fiber import mean,circuit,geometry,torus_coefficients
from qru.noise import density_output
from qru.circuit import qru_output,parameter_shift_prediction_jacobian
from qru.depth_family import branch_theta,branch_tag
from qru.path_geometry import sinusoidal_fiber

class NoisyFiber(unittest.TestCase):
    def test_all_three_harmonics_against_density_matrices(self):
        rng=np.random.default_rng(771)
        x=rng.uniform(0,4,13)
        for k in range(72):
            theta=rng.uniform(-np.pi,np.pi,(2,3));g=rng.uniform()
            al=rng.uniform(.1,3,2);p=rng.uniform(-np.pi,np.pi,2)
            a,b,c=torus_coefficients(theta,g);changed=theta.copy();changed[:,2]+=p
            model=mean(a,a+b,x,al,p)+np.real(c*np.exp(1j*(sum(al)*x+sum(p))))
            np.testing.assert_allclose(model,density_output(x,changed,al,g),atol=4e-14,rtol=0)

    def test_reconstruct_boundary_and_isolated_point(self):
        rng=np.random.default_rng(271)
        for g in (.2,.7,.99):
            for r in (g*.8,g*np.sqrt(1-g*g),g,g*np.sqrt(2-g*g)):
                phi=.47; total=r*np.exp(1j*phi);m,rad,iso=geometry(r,phi,g)
                for a in m+rad*np.exp(1j*rng.uniform(-np.pi,np.pi,21)):
                    np.testing.assert_allclose(torus_coefficients(circuit(a,total,g),g),[a,total-a,0],atol=5e-13)
                if iso:
                    np.testing.assert_allclose(torus_coefficients(circuit(0,total,g),g),[0,total,0],atol=4e-14)
            with self.assertRaises(ValueError):geometry((1+g*np.sqrt(2-g*g))/2,.5,g)

    def test_two_clock_quadratures_recover_complex_A(self):
        center,rad,_=geometry(.6,.24,.7);a=center+rad*np.exp(1j*.68);r=.6*np.exp(1j*.24)
        observed=mean(a,r,np.array([0,np.pi/2]),phase=(0,np.pi))
        self.assertAlmostEqual(((r-(observed[0]-1j*observed[1]))/2).real,a.real)
        self.assertAlmostEqual(((r-(observed[0]-1j*observed[1]))/2).imag,a.imag)

    def test_ideal_local_rank_and_quartic_directions(self):
        x=np.arange(64)*2*np.pi/64
        twins=sinusoidal_fiber(.6,.3);a,b=twins['A'],twins['B']
        for th,rank in [(a,2),(b,3)]:
            j=parameter_shift_prediction_jacobian(x,th,[1,2])
            self.assertEqual(np.linalg.matrix_rank(j,tol=1e-10),rank)
        r,phi=.6,.3
        du=np.sqrt(1-r*r)
        bprime=du*np.exp(-2j*phi)*(1-1j)
        tangent=np.array([[1,-1,0],[bprime.real/du,0,-bprime.imag/r]])
        j=parameter_shift_prediction_jacobian(x,a,[1,2])
        np.testing.assert_allclose(j@tangent.ravel(),0,atol=1e-12)
        def mse(eps):
            return np.mean((qru_output(x,a+eps*tangent,[1,2])-r*np.cos(x+phi))**2)
        np.testing.assert_allclose(mse(.0004)/mse(.0002),16.,rtol=.004)

    def test_dyadic_family_and_blind_coset(self):
        rng=np.random.default_rng(700)
        for L in range(1,9):
            al=2.**np.arange(L);x=np.linspace(-.8,1.2,17)
            for k in range(1,L+1):
                th=branch_theta(L,k,.63,.7)
                np.testing.assert_allclose(qru_output(x,th,al),.63*np.cos(x+.7),atol=1e-13)
                new=rng.uniform(.5,4,L);p=rng.uniform(-.5,.8,L);th[:,2]+=p;s=branch_tag(L,k)
                np.testing.assert_allclose(qru_output(x,th,new),.63*np.cos((s@new)*x+s@p+.7),atol=1e-13)
            th=rng.uniform(-2,2,(L,3));base=qru_output(x+.27,th,al);th[:,2]+=.27*al
            np.testing.assert_allclose(qru_output(x,th,al),base,atol=1e-13)
