"""Noisy fibre topology and equal-budget prediction."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
    path=ROOT/'results/predictive/dephased_streams.json'
    data=json.loads(path.read_text())['summary']
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,(a,b,c)=plt.subplots(1,3,figsize=(10,3.35),gridspec_kw={'width_ratios':[1,1,1.35]})
    fig.subplots_adjust(left=.081,right=.992,top=.82,bottom=.245,wspace=.52)
    gam=.7;h=1-gam**2;t=np.linspace(0,2*np.pi,512)
    for ax,r,letter in [(a,.6,'a'),(b,.8,'b')]:
        m=r/(1+h);rad=np.sqrt(h*(gam**2*(1+h)-r*r))/(1+h)
        ax.plot(m+rad*np.cos(t),rad*np.sin(t),color='#007a78',lw=2.4)
        ax.axhline(0,color='#a4adb7',lw=.8);ax.axvline(0,color='#a4adb7',lw=.8)
        if r<=gam:ax.scatter(0,0,marker='D',color='#944033',s=37,zorder=4)
        ax.set(xlabel='Re A',xlim=(-.12,.86),ylim=(-.34,.34),xticks=[0,.4,.8],
               yticks=[-.3,0,.3],title=f'{letter}  r = {r:.1f}')
        ax.set_aspect('equal')
    a.set_ylabel('Im A')
    c.set_yscale('log');c.set_ylim(.00075,.022)
    modes=['matched_passive','matched_phase','binary_passive','binary_phase']
    columns=['#9cbebe','#007a78','#e2b4a7','#944033']
    names=['Circle / passive','Circle / phase','Binary / passive','Binary / phase']
    for j,(m,n,col) in enumerate(zip(modes,names,columns)):
        means=np.array([d['mean_mse'][m] for d in data[:2]])
        lo,hi=np.array([d['mean_mse_ci95'][m] for d in data[:2]]).T
        c.bar(np.arange(2)+(j-1.5)*.19,means-.00075,width=.17,yerr=[means-lo,hi-means],
              color=col,edgecolor='#213141',linewidth=.45,label=n,bottom=.00075,
              error_kw={'ecolor':'#213141','elinewidth':.8,'capsize':2,'capthick':.8})
    c.set(title='c  Forecast error',ylabel='Early MSE',xticks=[0,1],xticklabels=['r = 0.6','r = 0.8'])
    c.grid(axis='y',alpha=.25);c.set_axisbelow(True)
    hh,ll=c.get_legend_handles_labels()
    fig.legend(hh,ll,loc='lower center',bbox_to_anchor=(.5,.01),ncol=4,frameon=False)
    out=ROOT/'build/figures';out.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png'):fig.savefig(out/f'fig6_noisy_fiber.{ext}',dpi=300,bbox_inches='tight')
if __name__=='__main__':main()
