"""Equal-shot forecasts under crossed path supports and uncertain coherence."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TEAL='#007a78'
BRICK='#944033'
BLUE='#385780'
GREY='#526171'


def main():
    path=ROOT/'results/predictive/noisy_transfer.json'
    d=json.loads(path.read_text())
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.titlesize':11})
    fig,(a,b)=plt.subplots(1,2,figsize=(8.7,3.3),gridspec_kw={'width_ratios':[1,1.18]})
    fig.subplots_adjust(left=.105,right=.98,top=.89,bottom=.25,wspace=.37)
    for idx,(model,color,symbol) in enumerate([('circle',TEAL,'o'),('hybrid',BLUE,'s')]):
        v=np.array([d['crossed'][g]['differences'][model+'_phase - binary_phase']
                    for g in ('circle','pure')])*1e3
        a.errorbar(np.arange(2)+(idx-.5)*.13,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],
                   fmt=symbol,markersize=5,capsize=3,color=color,label=model.capitalize())
    a.axhline(0,c='#93a0aa',lw=1,zorder=0)
    a.set(title='a  Path support ($r=0.7$)',ylabel=r'MSE minus binary ($\times 10^3$)',
          xticks=[0,1],xticklabels=['Mixed circle','Pure A or B'])
    a.set_xlim(-.36,1.38);a.set_ylim(-12.4,3.3)
    a.legend(frameon=False,loc='lower right',fontsize=9,handlelength=1.2)

    for model,style,color,symbol,name in [
        ('fixed','--',BRICK,'^',r'Fixed $\gamma=0.7$'),
        ('marginal','-',GREY,'o','Uncertain'),
        ('cal64','-',TEAL,'s','64 calibration shots'),
        ('oracle',':',BLUE,'D','Known')]:
        vals=[z['mean_mse'][model+'_phase']*1e3 for z in d['calibration']]
        b.plot(range(3),vals,linestyle=style,color=color,marker=symbol,ms=4.6,lw=1.45,label=name)
    b.set(title='b  Coherence calibration ($r=0.6$)',ylabel=r'Early MSE ($\times 10^3$)',
          xticks=range(3),xticklabels=['0.52','0.70','0.90'],xlabel='Target coherence')
    b.set_xlim(-.16,2.16);b.set_ylim(1.38,4.94)
    b.grid(axis='y',alpha=.19);b.set_axisbelow(True)
    b.legend(frameon=False,fontsize=8.8,loc='upper right',handlelength=1.6)
    out=ROOT/'build/figures';out.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png'):
        fig.savefig(out/f'appendix_G2_noisy_transfer.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
