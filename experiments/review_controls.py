"""Paired bootstrap sensitivity and a chronological nonlinear passive control."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def nonlinear(values,train,bandwidth=.35,ridge=.1):
    """Lag-one Gaussian kernel ridge with a rolling prefix-only fit."""
    values=np.asarray(values,float)
    center=values[:train].mean();scale=np.max(abs(values[:train]-center))/.8
    variance=values[:train].var();y=(values-center)/scale
    err={1:[],5:[]}
    for t in range(train-1,len(y)-5):
        start=0 if t==train-1 else max(0,t-40)
        z=y[start:t];res=y[start+1:t+1]
        k=np.exp(-.5*((z[:,None]-z[None,:])/bandwidth)**2)
        bias=res.mean();coeff=np.linalg.solve(k+ridge*np.eye(len(z)),res-bias);p=y[t]
        for h in range(1,6):
            p=float(bias+np.exp(-.5*((p-z)/bandwidth)**2)@coeff)
            if h in err:err[h].append((p-y[t+h])**2*scale**2/variance)
    return {h:float(np.mean(v)) for h,v in err.items()}

def run():
    data=json.loads((ROOT/'results/predictive/streams.json').read_text())
    trials=data['controlled_trials']; contrasts=[]
    rng=np.random.default_rng(251126)
    seeds=sorted({z['seed'] for z in trials});ix=rng.integers(0,len(seeds),(200000,len(seeds)))
    for scenario in sorted({z['scenario'] for z in trials}):
        for window in ('early','boundary'):
            rr={(z['seed'],z['policy']):z[f'{window}_future_mse'] for z in trials
                if z['scenario']==scenario and z['horizon']==5}
            d=np.array([rr[s,'passive']-rr[s,'phase'] for s in seeds])
            boot=d[ix].mean(axis=1)
            unadj=np.quantile(boot,[.025,.975]).tolist()
            adj=np.quantile(boot,[.025/20,1-.025/20]).tolist()
            # Sensitivity only. The margins were not preregistered.
            eq90=np.quantile(boot,[.05,.95]).tolist()
            contrasts.append(dict(scenario=scenario,window=window,gain=float(d.mean()),nominal95=unadj,
                bonferroni20=adj,bootstrap90=eq90,
                equivalent_001=eq90[0]>-.001 and eq90[1]<.001,
                equivalent_002=eq90[0]>-.002 and eq90[1]<.002))
    real=[]
    series=json.loads((ROOT/'data/real_series.json').read_text())
    for name,item in series.items():
        key=list(item['rows'][0])[1];values=[float(z[key]) for z in item['rows']]
        base=nonlinear(values,80 if name=='sunspots' else 20)
        for h,val in base.items():
            rec=dict(dataset=name,horizon=h,kernel_ridge=val)
            for m in ('qru','ar1','persistence'):
                v=[z['normalized_mse'] for z in data['real_summary']
                   if z['dataset']==name and z['horizon']==h and z['method']==m]
                rec[m]=float(np.mean(v));rec[m+'_sd']=float(np.std(v,ddof=1))
            real.append(rec)
    return dict(protocol=dict(bootstrap_seed=251126,bootstrap_resamples=200000,
        family='10 scenarios x 2 windows at h=5, paired phase minus passive loss improvement',
        equivalence_scope='exploratory 90% percentile intervals, margins .001 and .002 fixed for sensitivity only',
        nonlinear='lag one, Gaussian kernel ridge bandwidth .35 and ridge .1 in prefix-scaled units, 40-sample rolling window, fixed without tuning'),
        contrasts=contrasts,real=real)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    d=run();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2)+'\n')
    print([z for z in d['contrasts'] if z['scenario']=='abrupt_planned'],d['real'])
