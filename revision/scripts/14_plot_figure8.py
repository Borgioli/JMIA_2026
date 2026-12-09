"""Render Figure 8 from the complete corrected threshold-sweep summaries."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(source,destination):
    d=pd.read_csv(source)
    params=['b_super','b_top','s_very','s_precise','s_uncertain']
    labels=[r'$\tau^{B}_{\mathrm{def}}$',r'$\tau^{B}_{\mathrm{cand}}$',r'$\tau^{S}_{\mathrm{def}}$',r'$\tau^{S}_{\mathrm{cand}}$',r'$\tau^{S}_{\mathrm{uncertain}}$']
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'Liberation Sans','font.size':7,'axes.labelsize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.edgecolor':'#9AA5AD','axes.linewidth':.6})
    fig,axes=plt.subplots(1,5,figsize=(7.1,1.8),sharey=True,gridspec_kw=dict(wspace=.15,left=.065,right=.995,top=.86,bottom=.26))
    lower=min(0,float((d['mean']-d.sd).min())-.04)
    upper=max(1.06,float((d['mean']+d.sd).max())+.06)
    for i,(ax,p,label) in enumerate(zip(axes,params,labels)):
        g=d[d.threshold==p].sort_values('value')
        assert len(g) in [4,5] and g['mean'].between(0,1).all()
        ax.errorbar(g.value,g['mean'],yerr=g.sd,fmt='-o',color='#4FA95A',ecolor='#8FBE95',lw=1.1,elinewidth=.8,capsize=2,ms=3.5,mec='white',mew=.6)
        for x,y in zip(g.value,g['mean']):
            ax.annotate(f'{y:.2f}',(x,y),xytext=(0,5),textcoords='offset points',ha='center',fontsize=6.5,fontweight='bold',color='#1F2A33',bbox=dict(boxstyle='round,pad=.1',fc='white',ec='none',alpha=.85))
        ax.set_xticks(g.value);ax.set_xlim(g.value.min()-.8,g.value.max()+.8);ax.set_ylim(lower,upper);ax.set_yticks([0,.25,.5,.75,1]);ax.set_xlabel(label,labelpad=2)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#E6E9EC',lw=.5);ax.set_axisbelow(True)
        ax.text(0,1.04,'ABCDE'[i],transform=ax.transAxes,fontweight='bold',fontsize=9)
    axes[0].set_ylabel('Answer Accuracy')
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination.with_suffix('.pdf'));fig.savefig(destination.with_suffix('.png'),dpi=300);plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();plot(a.summary,a.output)
