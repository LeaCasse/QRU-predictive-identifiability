"""Channel observability witnesses and exact finite-shot discrimination."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qru.noise import density_output, dephasing_twins


def dephasing_blind_twins():
    """A pure third-harmonic pair, identical at every interlayer Z coherence."""
    return {
        sign: np.array([[np.pi/2, 0., sign*np.pi/3],
                        [np.arctan(.5), 0., -sign*np.pi/3]])
        for sign in (1,-1)
    }


def binomial_risks(c, n):
    """Bayes classification error and normalized squared risk, equal prior."""
    if n == 0 or c == 0:
        return .5, 1.0
    if c == 1:
        return 0.0, 0.0
    k = np.arange(n+1)
    a = binom.pmf(k, n, (1+c)/2)
    b = a[::-1]
    posterior_loss = np.divide(2*a*b,a+b,out=np.zeros_like(a),where=(a+b)>0)
    return float(.5*np.minimum(a,b).sum()), float(posterior_loss.sum())


def shots_for_error(c, target=.05):
    if c==0:
        return None
    p=(1+c)/2
    def risk(n):
        return binom.cdf((n-1)//2, n, p) + (0.5*binom.pmf(n//2,n,p) if n%2==0 else 0)
    lo,hi=0,1
    while risk(hi)>target:
        hi*=2
    while hi-lo>1:
        m=(hi+lo)//2
        if risk(m)<=target: hi=m
        else: lo=m
    return hi


def verify():
    rng=np.random.default_rng(44091)
    affine_error=0.0
    for L in (2,3,4,6):
        for gap in range(1,L):
            for _ in range(8):
                theta=rng.uniform(-np.pi,np.pi,size=(L,3))
                alpha=rng.uniform(.3,4.,size=L)
                x=rng.uniform(-np.pi,np.pi,size=11)
                zero,one=[density_output(x,theta,alpha,g,after_layer=gap) for g in (0.,1.)]
                g=rng.uniform(0,1)
                actual=density_output(x,theta,alpha,g,after_layer=gap)
                affine_error=max(affine_error,float(np.max(np.abs(actual-(1-g)*zero-g*one))))
    x=np.linspace(0,2*np.pi,129)
    pair=dephasing_blind_twins()
    rows=[]
    for g in np.linspace(0,1,41):
        plain=[density_output(x,t,[1.,2.],g) for t in pair.values()]
        probe=[density_output([np.pi/2],t+[[0,0,0],[0,0,np.pi]],[1.,2.],g)[0] for t in pair.values()]
        calibrated=dephasing_twins(g)
        best=[density_output([0],t+[[0,0,0],[0,0,np.pi]],[1.,2.],g)[0] for t in calibrated.values()]
        rows.append(dict(gamma=float(g),passive_max_error=float(np.max(np.abs(np.array(plain)-g*np.cos(3*x)/np.sqrt(5)))),
             phase_gap=float(probe[0]-probe[1]),calibrated_gap=float(best[1]-best[0]),
             typical_risk=binomial_risks(g/np.sqrt(2),1)[1],optimal_risk=binomial_risks(g,1)[1],
             typical_shots=shots_for_error(g/np.sqrt(2)),optimal_shots=shots_for_error(g)))
    return dict(seed=44091, affine_configurations=88, affine_max_error=affine_error, rows=rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    d=verify()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    k=min(d['rows'],key=lambda r:abs(r['gamma']-.7))
    print(d['affine_max_error'],max(r['passive_max_error'] for r in d['rows']),k)
