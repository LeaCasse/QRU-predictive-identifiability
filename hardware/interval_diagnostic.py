"""Cross-acquisition diagnostics with common post-SX noise on a reconstructed template."""
import argparse,json,sys,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hardware.metric_noise import reconstructed_gates
from qru.noise import density_output

class Model:
    def __init__(self,rows):
        gs=[reconstructed_gates(r) for r in rows]
        assert all([g['name'] for g in a]==[g['name'] for g in gs[0]] for a in gs)
        self.seq=[]
        for layer in zip(*gs):
            if layer[0]['name']=='rz':
                a=np.array([g['angle'] for g in layer])
                self.seq.append((np.cos(a),np.sin(a)))
            else:self.seq.append(None)
        self.n=len(rows)

    def predict(self,p):
        # Loss per SX interval in units of that interval; no absolute time claim.
        s1,sp,angle=p
        a=np.exp(-s1/2-sp);b=np.exp(-s1)
        co,si=np.cos(angle),np.sin(angle)
        x=np.zeros(self.n);y=x.copy();z=np.ones(self.n)
        for g in self.seq:
            if g is not None:
                c,s=g;x,y=c*x-s*y,s*x+c*y
            else:
                y,z=-z,y
                x,y=co*x-si*y,si*x+co*y
                x,y,z=a*x,a*y,b*z+(1-b)
        return z

def run():
    d=[json.loads((ROOT/'results/hardware'/name).read_text())
       for name in ('qpu_baseline.json','qpu_baseline_rep2.json')]
    xs=sorted({r['x'] for r in d[0]['rows']})
    rows=[[next(r for r in job['rows'] if r['x']==x and r['branch']==b)
           for x,b in itertools.product(xs,'AB')] for job in d]
    models=[Model(r) for r in rows]
    em=json.loads((ROOT/'results/hardware/calibration_metrics.json').read_text())['readout_error']
    obs=np.array([[(r['counts']['0']-r['counts']['1'])/sum(r['counts'].values()) for r in a] for a in rows])
    sig=np.sqrt(np.maximum(1-obs**2,1e-6)/8192)
    ideal=np.array([m.predict([0,0,0]) for m in models])
    assert np.max(abs(ideal-[[r['ideal_mean'] for r in a] for a in rows]))<1e-12
    gap=lambda y:y[::2]-y[1::2]
    pred=lambda i,z:(1-2*em)*models[i].predict(z)
    stats=[]
    for i in range(2):
        for label,kind in [('thermal',[0,1]),('thermal_z',[0,1,2])]:
            def full(p):
                f=np.zeros(3);f[kind]=p;return f
            starts=[np.array([.003,.004,*([v] if len(kind)==3 else [])]) for v in (0.,-.09,.09)]
            opt=min((least_squares(lambda p:(pred(i,full(p))-obs[i])/sig[i],z,
                       bounds=([0.,0.,*([-.3] if len(kind)==3 else [])],
                               [.3,.3,*([.3] if len(kind)==3 else [])])) for z in starts),key=lambda r:r.cost)
            j=1-i;f=full(opt.x);ev=pred(j,f)
            stats.append(dict(model=label,train=i+1,test=j+1,fit=f.tolist(),
                train_gap_rmse=float(np.sqrt(np.mean((gap(pred(i,f))-gap(obs[i]))**2))),
                test_gap_rmse=float(np.sqrt(np.mean((gap(ev)-gap(obs[j]))**2))),
                common_readout_only_test_rmse=float(np.sqrt(np.mean((gap(pred(j,[0,0,0]))-gap(obs[j]))**2))),
                predicted_gaps=gap(ev).tolist(),observed_gaps=gap(obs[j]).tolist()))
    analytic_A=np.array([[0,np.pi,0],[0,0,0]])
    analytic_B=np.array([[0,np.pi/2,np.pi/2],[np.pi/2,0,0]])
    x=np.linspace(0,2*np.pi,513,endpoint=False)
    delay=[]
    for k in range(9):
        tau=k/4;g=np.exp(-tau)
        delta=density_output(x,analytic_A,[1,2],g)-density_output(x,analytic_B,[1,2],g)
        delay.append(dict(normalized_delay=tau,gamma=float(g),predicted_gap_pi=float(-(1-g)),
            cos3_amplitude=float(2*np.mean(delta*np.cos(3*x))),formula_residual=float(np.max(abs(delta-(1-g)*np.cos(x)*np.cos(2*x))))))
    return dict(protocol='fit 12 branch means in one acquisition, assess six gaps in the other; single effective common channel after each of eight reconstructed SX gates; common symmetric readout from scalar calibration',
        caveat='same inputs across acquisitions; not identification, not executed-ISA recovery, and not an inference of absolute T1/T2',
        xs=xs,cross_acquisition=stats,delay_simulation=delay)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    d=run();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2)+'\n')
    print([(r['model'],r['train'],r['test_gap_rmse']) for r in d['cross_acquisition']])
