"""Paired shot-label and trace-matched isotropic gradient noise."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.branch_selection import output_jacobian,unpack
from qru.path_geometry import depth_two_amplitudes,sinusoidal_fiber

def run(n=256,steps=1200):
    seeds=np.arange(43100,43100+n)
    init=np.stack([np.random.default_rng(int(s)).uniform(-np.pi,np.pi,5) for s in seeds])
    x=2*np.pi*np.arange(32)/32
    xx=np.broadcast_to(x,(n,32));y=.7*np.cos(x+.3);var=(1-y*y)/128
    pp=(1+y)/2
    refs=sinusoidal_fiber(.7,.3)
    ref={k:np.array(list(depth_two_amplitudes(v).values())) for k,v in refs.items()}
    traj=[]
    for mode in ('shot','anisotropic','isotropic'):
        rng=np.random.default_rng(281126);p=init.copy();tr=[]
        for _ in range(steps):
            values,J=output_jacobian(p,xx)
            trace=np.einsum('nij,j,nij->n',J,var,J)/32**2
            labels=2*rng.binomial(128,pp,size=xx.shape)/128-1
            normal=rng.standard_normal((n,5))
            label_normal=rng.standard_normal(xx.shape)
            clean=np.mean((values-y)[:,None,:]*J,axis=2)
            if mode=='shot':noise=np.mean((y-labels)[:,None,:]*J,axis=2)
            elif mode=='anisotropic':noise=np.mean((np.sqrt(var)*label_normal)[:,None,:]*J,axis=2)
            else:noise=np.sqrt(trace[:,None]/5)*normal
            p-=.15*(clean+noise);tr.append(float(np.mean(trace)))
        def classify(z):
            a=np.array(list(depth_two_amplitudes(unpack(z)).values()))
            d={k:float(np.linalg.norm(a-v)) for k,v in ref.items()}
            return min(d,key=d.get),min(d.values())
        for seed,z in zip(seeds,p):
            def loss(v):return output_jacobian(v[None,:],x[None,:])[0][0]-y
            def jac(v):return output_jacobian(v[None,:],x[None,:])[1][0].T
            v=least_squares(loss,z,jac=jac,gtol=1e-12,ftol=1e-12,xtol=1e-12,max_nfev=500).x
            branch,distance=classify(v)
            traj.append(dict(seed=int(seed),mode=mode,raw_nearest=classify(z)[0],raw_mse=float(np.mean(loss(z)**2)),
                completion_mse=float(np.mean(loss(v)**2)),branch=branch if distance<1e-5 else 'unresolved',
                raw_angles=z.tolist(),completed_angles=v.tolist(),mean_covariance_trace=float(np.mean(tr))))
    by=lambda name:[a for a in traj if a['mode']==name]
    comparisons={}
    for m1,m2 in [('shot','isotropic'),('anisotropic','isotropic'),('shot','anisotropic')]:
        left,right=by(m1),by(m2)
        ab=sum(a['branch']=='A' and b['branch']=='B' for a,b in zip(left,right))
        ba=sum(a['branch']=='B' and b['branch']=='A' for a,b in zip(left,right))
        comparisons[m1+'_vs_'+m2]=dict(A_to_B=ab,B_to_A=ba,p=float(binomtest(ab,ab+ba).pvalue) if ab+ba else 1.)
    return dict(protocol=dict(n=n,steps=steps,gradient='half MSE on 32 sites',shots_per_label=128,
        matching='anisotropic Gaussian matches the full conditional covariance; isotropic matches trace/5 at each current parameter vector',
        step=.15,completion='parameterized trust-region least squares with analytic Jacobian, tolerances 1e-12, cap 500'),
        summary={mode:dict(A=sum(a['branch']=='A' for a in by(mode)),B=sum(a['branch']=='B' for a in by(mode)),
            median_raw_mse=float(np.median([a['raw_mse'] for a in by(mode)]))) for mode in ('shot','anisotropic','isotropic')},
        switches=comparisons,
        trials=traj)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--runs',type=int,default=256);p.add_argument('--steps',type=int,default=1200)
    a=p.parse_args();d=run(a.runs,a.steps);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['summary'],d['switches'])
