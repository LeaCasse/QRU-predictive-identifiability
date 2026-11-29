"""Crossed path supports and coherence calibration at equal stream shot budgets."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from qru.noisy_fiber import circuit, geometry, mean, minimum_coherence
from qru.noise import density_output


def fibre(radius,gamma,grid):
    """Zero-phase hypotheses and weights, including the separate B point."""
    center,rad,pure_b=geometry(radius,0.,gamma)
    a=center+rad*np.exp(2j*np.pi*np.arange(grid)/grid)
    w=np.full(grid,1/grid)
    if pure_b:
        a=np.r_[a,0j]
        w=np.r_[.75*w,.25]
    return a,w


def draw(seed,r,gamma,generator):
    rng=np.random.default_rng(seed)
    phi,beta=rng.uniform(-np.pi,np.pi,2)
    pure_a=rng.integers(2)
    onset=int(rng.integers(70,91))
    if generator=='pure':
        if r != gamma:
            raise ValueError("Both pure branches require r=gamma at nonideal coherence.")
        a=r if pure_a else 0.
    elif generator=='circle':
        center,rad,_=geometry(r,0.,gamma)
        a=center+rad*np.exp(1j*beta)
    else:
        raise ValueError("Unknown target support.")
    return (a*np.exp(1j*phi),r*np.exp(1j*phi),float(phi),onset,
            rng.random((180,4)),int(rng.integers(0,2**32)))


def evidence(target,R,phi,onset,uniforms,hypotheses):
    """Log likelihoods and future means, shared by all priors within each policy."""
    stop=onset+15
    x=2*np.pi*np.mod(.381966*np.arange(185)+.137,1)
    scale=2+.16*(np.arange(185)>=onset)
    A=hypotheses*np.exp(1j*phi)
    future=np.arange(onset,stop)+5
    target_f=mean(target,R,x[future],(1,scale[future]))
    design_f=mean(A,R,x[future,None],(1,scale[future,None]))
    current=(1,scale[:stop])
    obs=mean(target,R,x[:stop],current)
    obs_p=mean(target,R,x[:stop],current,(0,np.pi/2))
    y=np.where(uniforms[:stop]<(1+obs[:,None])/2,1,-1)
    yp=np.where(uniforms[:stop,3]<(1+obs_p)/2,1,-1)
    settings=(1,scale[:stop,None])
    pred=mean(A,R,x[:stop,None],settings)
    pred_p=mean(A,R,x[:stop,None],settings,(0,np.pi/2))
    def loglik(shots,expected):
        return np.log(np.clip((1+shots[:,None]*expected)/2,1e-15,1.))
    base=sum(loglik(y[:,i],pred) for i in range(3))
    ids=np.arange(onset,stop)-1
    ll={k:np.cumsum(base+last,axis=0)[ids]
        for k,last in [('passive',loglik(y[:,3],pred)),('phase',loglik(yp,pred_p))]}
    return ll,design_f,target_f


def score(ev,priors):
    ll,f,truth=ev
    losses={}
    for policy,loglik in ll.items():
        for model,(indices,w) in priors.items():
            z=loglik[:,indices]+np.log(w)
            prediction=np.sum(np.exp(z-logsumexp(z,axis=1,keepdims=True))*f[:,indices],axis=1)
            losses[model+'_'+policy]=float(np.mean((prediction-truth)**2))
    return losses


def physical_error(A,R,gamma):
    x=np.array([.13,.78,1.7])
    p=(.31,-.8); sched=(.73,2.19)
    th=circuit(A,R,gamma)
    th[:,2]+=p
    return float(np.max(abs(density_output(x,th,sched,gamma)-mean(A,R,x,sched,p))))


def support_trial(seed,r=.7,grid=96):
    a,w=fibre(r,r,grid)
    pure=np.array([0,len(a)-1])
    if not np.allclose(a[pure],[r,0j],atol=2e-14,rtol=0):
        raise ValueError("Pure hypotheses must be the anchored circle point and the B point.")
    hybrid=.5*w
    hybrid[pure]+=.25
    priors={'binary':(pure,[.5,.5]),'circle':(np.arange(len(a)),w),
            'hybrid':(np.arange(len(a)),hybrid)}
    records={}
    for gen in ('circle','pure'):
        A,R,phi,onset,uniforms,_=draw(seed,r,r,gen)
        records[gen]={'mse':score(evidence(A,R,phi,onset,uniforms,a),priors),
                      'target_A':[A.real,A.imag], 'density_error':physical_error(A,R,r)}
    return records


def calibration_design(r,n_gamma,grid):
    # Midpoints of a uniform coherence prior restricted to passive feasibility.
    lo=minimum_coherence(r)
    nodes=lo+(1-lo)*(np.arange(n_gamma)+.5)/n_gamma
    fs=[fibre(r,g,grid) for g in nodes]
    a=np.concatenate([f[0] for f in fs])
    w=np.concatenate([f[1] for f in fs])/n_gamma
    gh=np.repeat(nodes,[len(f[0]) for f in fs])
    return a,w,gh,nodes


def calibration_trial(seed,r,gamma,design,grid,n_cal=64,n_short=16):
    A,R,phi,onset,uniforms,cal_seed=draw(seed,r,gamma,'circle')
    a,w,gh,_=design
    a0,w0=fibre(r,.7,grid)
    ac,wc=fibre(r,gamma,grid)
    all_a=np.r_[a,a0,ac]
    idx=np.arange(len(a))
    counts=(np.random.default_rng(cal_seed).random(n_cal)<(1+gamma)/2).astype(int)
    def update(k):
        wins=counts[:k].sum()
        z=np.log(w)+wins*np.log((1+gh)/2)+(k-wins)*np.log((1-gh)/2)
        return np.exp(z-logsumexp(z))
    priors={'marginal':(idx,w),'cal16':(idx,update(n_short)),'cal64':(idx,update(n_cal)),
            'fixed':(np.arange(len(a),len(a)+len(a0)),w0),
            'oracle':(np.arange(len(a)+len(a0),len(all_a)),wc)}
    return {'mse':score(evidence(A,R,phi,onset,uniforms,all_a),priors),
            'x_plus16':int(counts[:n_short].sum()),'x_plus64':int(counts.sum()),
            'density_error':physical_error(A,R,gamma)}


def summarize(rows,comparisons,seed):
    vals={k:np.array([rec['mse'][k] for rec in rows]) for k in rows[0]['mse']}
    ix=np.random.default_rng(seed).integers(0,len(rows),(20000,len(rows)))
    diffs={}
    for reported,base in comparisons:
        v=vals[reported]-vals[base]
        diffs[reported+' - '+base]=[float(v.mean()),*np.quantile(v[ix].mean(1),[.025,.975]).tolist()]
    return {'mean_mse':{k:float(v.mean()) for k,v in vals.items()},'differences':diffs,
            'density_error':max(d['density_error'] for d in rows)}


def run(n=128,n_gamma=25,grid=48):
    if n<2 or n_gamma<2 or grid<4:
        raise ValueError("Use at least two seeds, two coherences and four phase grid points.")
    ss=range(61100,61100+n)
    cs=range(62100,62100+n)
    crossed=[support_trial(i) for i in ss]
    sm={k:summarize([d[k] for d in crossed],[(j+'_'+p,'binary_'+p)
        for j in ('circle','hybrid') for p in ('passive','phase')],93001+l)
        for l,k in enumerate(('circle','pure'))}
    design=calibration_design(.6,n_gamma,grid)
    cohorts=[]
    for l,g in enumerate((.52,.7,.9)):
        rows=[calibration_trial(i,.6,g,design,grid) for i in cs]
        contrasts=[(j+'_'+p,base+'_'+p) for j,base in
                   [('fixed','marginal'),('marginal','cal16'),('marginal','cal64'),('cal64','oracle')]
                   for p in ('passive','phase')]
        cohorts.append(dict(gamma=g,**summarize(rows,contrasts,94001+l),rows=rows))
    return {'protocol':{'seeds_per_cohort':n,'seed_cross':61100,'seed_calibration':62100,
        'radius_cross':.7,'gamma_cross':.7,'radius_calibration':.6,'gamma_grid':design[-1].tolist(),
        'circle_grid_cross':96,'circle_grid_calibration':grid,'calibration_shots':[16,64],
        'shots_per_step':4,'horizon':5,'early_origins':15,'bootstrap_replicates':20000},
        'crossed':sm,'crossed_rows':crossed,'calibration':cohorts}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,default=128)
    p.add_argument('--gamma-grid',type=int,default=25)
    p.add_argument('--phase-grid',type=int,default=48)
    args=p.parse_args()
    out=run(args.seeds,args.gamma_grid,args.phase_grid)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
