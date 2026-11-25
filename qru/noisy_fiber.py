"""Exact two-upload sinusoidal fibre under a common interlayer Z channel."""
import numpy as np


def geometry(radius, phase, gamma):
    """Circle centre, radius, and attainability of the pure-B point."""
    if not 0 < gamma < 1 or not 0 < radius <= 1:
        raise ValueError("Require 0 < gamma < 1 and 0 < radius <= 1.")
    h = 1-gamma**2
    q = gamma**2*(1+h)-radius**2
    if q < -8*np.finfo(float).eps:
        raise ValueError("Sinusoid is outside the attainable set.")
    return radius*np.exp(1j*phase)/(1+h), np.sqrt(h*max(0.,q))/(1+h), radius <= gamma


def circuit(a, total, gamma):
    """Construct angles for a point of the exact fibre, including pure B."""
    b = total-a
    h = 1-gamma**2
    if abs(a) < 1e-14 and abs(total) <= gamma:
        return np.array([[0,np.arcsin(min(1.,abs(total)/gamma)),np.angle(total)+np.pi/2],
                         [np.pi/2,0,0]])
    if not np.isclose((abs(a)**2+abs(b)**2/h)/gamma**2,1.,atol=2e-12,rtol=2e-12):
        raise ValueError("Point is outside the fibre.")
    u = np.arctan2(abs(b)/np.sqrt(h),abs(a))
    return np.array([[np.arccos(gamma),np.pi,np.angle(b)],
                     [u,0,np.angle(b)+np.angle(a)]])


def mean(a, total, x, alpha=(1,2), phase=(0,0)):
    """A and total use cosine amplitudes (twice positive-tag Fourier coefficients)."""
    u=alpha[0]*x+phase[0]
    v=(alpha[1]-alpha[0])*x+phase[1]-phase[0]
    return np.real(total*np.exp(1j*u)+a*(np.exp(1j*v)-np.exp(1j*u)))


def torus_coefficients(theta, gamma):
    """All three independent cosine amplitudes for any two-upload circuit."""
    (t,z,b),(u,_,c)=theta
    a=.5*np.cos(u)*(np.cos(t)-gamma*np.cos(z)+1j*gamma*np.sin(t)*np.sin(z))*np.exp(1j*(c-b))
    b0=-gamma*np.sin(u)*(np.sin(t)*np.cos(z)+1j*np.sin(z))*np.exp(1j*b)
    c3=.5*np.cos(u)*(np.cos(t)+gamma*np.cos(z)+1j*gamma*np.sin(t)*np.sin(z))*np.exp(1j*(b+c))
    return np.array([a,b0,c3])
