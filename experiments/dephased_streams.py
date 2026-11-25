"""Four-shot forecasts on physically attainable, mixed dephased targets."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from qru.noisy_fiber import geometry,circuit,mean,torus_coefficients
from qru.noise import density_output

def trial(seed,r,gamma,n_grid=96):
    rng=np.random.default_rng(seed)
    phi=rng.uniform(-np.pi,np.pi);angle=rng.uniform(-np.pi,np.pi)
    change=int(rng.integers(70,91));total=r*np.exp(1j*phi)
    center,rad,pure_b=geometry(r,phi,gamma)
    truth=center+rad*np.exp(1j*angle)
    models={
        'matched':center+rad*np.exp(1j*(phi+2*np.pi*np.arange(n_grid)/n_grid)),
        'binary':np.array([0,total])
    }
    # Include isolated B with explicit 1/4 prior when it is attainable.
    weights={'binary':np.array([.5,.5]),'matched':np.ones(n_grid)/n_grid}
    if pure_b:
        models['matched']=np.r_[models['matched'],0]
        weights['matched']=np.r_[.75*weights['matched'],.25]
    # Targets are drawn on the circle to test mixed-path misspecification.
    x=2*np.pi*np.mod(.381966*np.arange(185)+.137,1)
    alpha=np.column_stack([np.ones(185),2+.16*(np.arange(185)>=change)])
    uniforms=rng.random((180,4))
    truth_future=mean(truth,total,x,alpha.T)
    records={}
    for policy in ['passive','phase']:
        for model,a in models.items():
            logp=np.log(weights[model]);loss=[]
            for j in range(180):
                af=alpha[j+5]
                loss.append(float((np.exp(logp)@mean(a,total,x[j+5],af)-truth_future[j+5])**2))
                for slot in range(4):
                    phase=(0,np.pi/2) if policy=='phase' and slot==3 else (0,0)
                    y=1 if uniforms[j,slot]<(1+mean(truth,total,x[j],alpha[j],phase))/2 else -1
                    p=np.clip((1+y*mean(a,total,x[j],alpha[j],phase))/2,1e-15,1)
                    logp+=np.log(p); logp-=logsumexp(logp)
            records[f'{model}_{policy}']=float(np.mean(loss[change:change+15]))
    theta=circuit(truth,total,gamma); p=(.31,-.8); angs=theta.copy();angs[:,2]+=p
    err=float(np.max(abs(density_output(x[:9],angs,[.73,2.19],gamma)-mean(truth,total,x[:9],[.73,2.19],p))))
    return dict(seed=seed,r=r,gamma=gamma,phi=phi,circle_phase=angle,change=change,
                target_A=[truth.real,truth.imag],mse=records,density_error=err)

def run(n=64):
    rows=[];summary=[]
    for gi,(gamma,radius) in enumerate([(0.7,.6),(0.7,.8),(0.9,.7),(0.5,.42)]):
        site=[trial(seed,radius,gamma) for seed in range(57100,57100+n)];rows.extend(site)
        rm={k:float(np.mean([z['mse'][k] for z in site])) for k in site[0]['mse']}
        rng=np.random.default_rng(86400+gi);ix=rng.integers(0,n,(20000,n))
        ci={}
        for name,k,j in [('acquisition','matched_passive','matched_phase'),('model','binary_phase','matched_phase')]:
            d=np.array([s['mse'][k]-s['mse'][j] for s in site])
            ci[name]=[float(d.mean()),*np.quantile(d[ix].mean(1),[.025,.975]).tolist()]
        summary.append(dict(gamma=gamma,r=radius,mean_mse=rm,paired_contrasts=ci))
    rng=np.random.default_rng(755);err=[]
    for _ in range(1000):
        gam=rng.uniform(.04,.999);r=rng.uniform(.01,gam*np.sqrt(2-gam*gam))
        ph,angle=rng.uniform(-np.pi,np.pi,2);total=r*np.exp(1j*ph)
        cen,rad,_=geometry(r,ph,gam);a=cen+rad*np.exp(1j*angle)
        th=circuit(a,total,gam);err.append(float(np.max(abs(torus_coefficients(th,gam)-[a,total-a,0]))))
    return dict(protocol=dict(seeds=n,seed_base=57100,shots_per_origin=4,horizon=5,stream_length=180,
        onset=[70,90],alpha_change=.16,known_current_radius_phase_gamma=True,known_future_schedule=True,
        target='uniform phase on the circle, including mixed relative phases',
        hypotheses='96 uniform circle points, plus mass .25 at A=0 where available; binary equal prior on A=0,R',
        window='first 15 post-onset origins, forecasts made before time-t shots',
        phase=[0,np.pi/2],bootstrap_replicates=20000),
        checks=dict(reconstructions=1000,max_torus_residual=max(err),
            max_density_error=max(r['density_error'] for r in rows)),
        summary=summary,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,default=64)
    a=p.parse_args();d=run(a.seeds);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(json.dumps(d['summary'],indent=2),flush=True)
